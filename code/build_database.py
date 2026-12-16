#!/usr/bin/env python3
"""Build the perceptual-hash card database.

Outputs, all index-aligned:
  data/card_hashes.npy     (N, 32) uint8
  data/card_metadata.json  N records
  data/failed_cards.json   faces that could not be hashed
  data/build_info.json     snapshot timestamp and hash parameters

Resumes automatically: anything already present in card_metadata.json is
skipped, so re-running after a crash or to retry failures is the same command.
"""

import argparse
import hashlib
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

import numpy as np
import requests
from PIL import Image
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from services.embedding_service import HASH_BYTES, HASH_SIZE, phash
from services.scryfall_services import HEADERS, get_bulk_metadata

DATA_DIR = Path(__file__).resolve().parent / "data"
IMAGE_CACHE_DIR = DATA_DIR / "image_cache"
CHECKPOINT_EVERY = 1000

IMAGE_SESSION = requests.Session()
IMAGE_SESSION.headers.update({**HEADERS, "Accept": "image/*"})
IMAGE_SESSION.mount("https://", HTTPAdapter(
    pool_maxsize=16,
    max_retries=Retry(
        total=5,
        backoff_factor=1,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset({"GET"}),
    ),
))


class RateLimiter:
    """Global minimum spacing between network requests, shared across threads."""

    def __init__(self, rps):
        self._interval = 1.0 / rps if rps > 0 else 0.0
        self._lock = threading.Lock()
        self._next = 0.0

    def wait(self):
        if not self._interval:
            return
        with self._lock:
            now = time.monotonic()
            sleep_for = max(0.0, self._next - now)
            self._next = max(now, self._next) + self._interval
        if sleep_for:
            time.sleep(sleep_for)


def database_paths(set_code=None):
    suffix = f"_{set_code}" if set_code else ""
    return {
        "hashes": DATA_DIR / f"card_hashes{suffix}.npy",
        "metadata": DATA_DIR / f"card_metadata{suffix}.json",
        "failed": DATA_DIR / f"failed_cards{suffix}.json",
        "info": DATA_DIR / f"build_info{suffix}.json",
    }


def write_json(path, payload):
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(payload, f, separators=(",", ":"))
    tmp.replace(path)


def write_npy(path, array):
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, array)
    tmp.replace(path)


def load_image(image_url, limiter, keep_cache=True):
    """Fetch an image, caching the exact bytes Scryfall served.

    The cached file is byte-identical to the download and is always what gets
    hashed, so a rebuild from cache reproduces the same hashes exactly. Saving
    a re-encoded JPEG instead would shift a few hash bits.
    """
    IMAGE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = IMAGE_CACHE_DIR / f"{hashlib.sha256(image_url.encode()).hexdigest()}.jpg"

    if path.exists():
        try:
            with Image.open(path) as cached:
                return cached.convert("RGB")
        except OSError:
            path.unlink(missing_ok=True)  # partial or corrupt cache entry

    limiter.wait()
    with IMAGE_SESSION.get(image_url, timeout=30) as response:
        response.raise_for_status()
        payload = response.content

    image = Image.open(BytesIO(payload)).convert("RGB")  # validate before caching
    if keep_cache:
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_bytes(payload)
        tmp.replace(path)
    return image


def hash_record(record, limiter, keep_cache):
    try:
        image = load_image(record["image_url"], limiter, keep_cache)
        bgr = np.asarray(image)[:, :, ::-1].copy()  # PIL is RGB, phash wants BGR
        return record, phash(bgr), None
    except Exception as exc:
        return record, None, f"{type(exc).__name__}: {exc}"


def build(set_code=None, workers=6, rps=10.0, keep_cache=True, rebuild=False):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    paths = database_paths(set_code)

    records, updated_at = get_bulk_metadata(set_code)

    if rebuild or not (paths["hashes"].exists() and paths["metadata"].exists()):
        hashes = np.zeros((0, HASH_BYTES), dtype=np.uint8)
        metadata = []
    else:
        hashes = np.load(paths["hashes"]).reshape(-1, HASH_BYTES)
        metadata = json.loads(paths["metadata"].read_text())
        if len(hashes) != len(metadata):
            raise ValueError(
                f"Misaligned database: {len(hashes)} hashes, "
                f"{len(metadata)} metadata records. Re-run with --rebuild."
            )
        print(f"Resuming from {len(metadata)} existing faces.")

    done = {(r["scryfall_id"], r["face_index"]) for r in metadata}
    pending = [r for r in records if (r["scryfall_id"], r["face_index"]) not in done]

    # Prices move daily, so refresh them for rows we already have.
    fresh = {r["scryfall_id"]: r for r in records}
    for row in metadata:
        source = fresh.get(row["scryfall_id"])
        if source:
            row["prices"] = source["prices"]
            row["prices_updated_at"] = updated_at

    print(f"{len(pending)} faces to hash.")
    if not pending:
        write_json(paths["metadata"], metadata)
        return hashes, metadata

    limiter = RateLimiter(rps)
    new_hashes, failed = [], []
    started = time.monotonic()

    def checkpoint():
        combined = np.concatenate([hashes, np.array(new_hashes, dtype=np.uint8)
                                   .reshape(-1, HASH_BYTES)])
        write_npy(paths["hashes"], combined)
        write_json(paths["metadata"], metadata)
        write_json(paths["failed"], failed)
        write_json(paths["info"], {
            "bulk_updated_at": updated_at,
            "prices_updated_at": updated_at,
            "hash_size": HASH_SIZE,
            "hash_bytes": HASH_BYTES,
            "count": len(combined),
            "set_code": set_code,
        })

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(pending), CHECKPOINT_EVERY):
            chunk = pending[start:start + CHECKPOINT_EVERY]
            # executor.map preserves input order, so the build is deterministic.
            results = pool.map(
                lambda r: hash_record(r, limiter, keep_cache), chunk
            )
            for record, card_hash, error in results:
                if error:
                    failed.append({
                        "scryfall_id": record["scryfall_id"],
                        "face_index": record["face_index"],
                        "name": record["name"],
                        "set": record["set"],
                        "image_url": record["image_url"],
                        "error": error,
                    })
                else:
                    new_hashes.append(card_hash)
                    metadata.append(record)

            checkpoint()
            processed = start + len(chunk)
            rate = processed / max(time.monotonic() - started, 1e-6)
            remaining = (len(pending) - processed) / max(rate, 1e-6)
            print(f"  {processed}/{len(pending)} | {rate:.1f}/s | "
                  f"{remaining / 60:.0f} min left | {len(failed)} failed")

    print(f"Done: {len(metadata)} hashes, {len(failed)} failures.")
    return np.load(paths["hashes"]).reshape(-1, HASH_BYTES), metadata


def refresh_prices(set_code=None):
    """Update prices in existing metadata without touching hashes or order."""
    paths = database_paths(set_code)
    metadata = json.loads(paths["metadata"].read_text())
    records, updated_at = get_bulk_metadata(set_code)
    fresh = {r["scryfall_id"]: r["prices"] for r in records}

    missing = 0
    for row in metadata:
        if row["scryfall_id"] in fresh:
            row["prices"] = fresh[row["scryfall_id"]]
            row["prices_updated_at"] = updated_at
        else:
            missing += 1

    write_json(paths["metadata"], metadata)
    info = json.loads(paths["info"].read_text()) if paths["info"].exists() else {}
    info["prices_updated_at"] = updated_at
    write_json(paths["info"], info)
    print(f"Refreshed {len(metadata) - missing} rows ({missing} not in bulk data).")
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build or refresh the card database.")
    parser.add_argument("--prices-only", action="store_true",
                        help="Refresh prices only; no downloads, no rehashing.")
    parser.add_argument("--rebuild", action="store_true",
                        help="Discard the existing database instead of resuming.")
    parser.add_argument("--set", dest="set_code",
                        help="Only process one set code, e.g. ltr.")
    parser.add_argument("--include-digital", action="store_true",
                        help="Include Arena/MTGO-only printings.")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--rps", type=float, default=10.0,
                        help="Global image requests per second.")
    parser.add_argument("--no-cache", action="store_true",
                        help="Do not keep downloaded images (~10 GB for a full build).")
    args = parser.parse_args()

    set_code = args.set_code.strip().lower() if args.set_code else None
    if set_code and not re.fullmatch(r"[a-z0-9-]+", set_code):
        raise SystemExit("Set code may contain only letters, numbers, and hyphens.")

    if args.prices_only:
        refresh_prices(set_code)
    else:
        build(
            set_code=set_code,
            workers=args.workers,
            rps=args.rps,
            keep_cache=not args.no_cache,
            rebuild=args.rebuild,
        )