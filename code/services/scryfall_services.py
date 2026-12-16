"""Scryfall access: bulk metadata download, price refresh, single-card lookups."""

import gzip
import json
import time
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

BASE_URL = "https://api.scryfall.com"
HEADERS = {"User-Agent": "MyMTGPriceChecker/1.0", "Accept": "application/json"}

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
BULK_DIR = DATA_DIR / "bulk"

SKIP_LAYOUTS = {
    # Not standard 63x88mm cards, or not real cards at all.
    "planar", "scheme", "vanguard", "emblem", "art_series",
    "token", "double_faced_token", "reversible_card",
}


SESSION = requests.Session()
SESSION.headers.update(HEADERS)
SESSION.mount("https://", HTTPAdapter(max_retries=Retry(
    total=5,
    backoff_factor=1,
    status_forcelist=(429, 500, 502, 503, 504),
    allowed_methods=frozenset({"GET", "POST"}),
)))


def image_targets(card):
    """Yield (face_index, image_url) for each physically scannable side.

    Split/flip/adventure cards have one printed image at the top level.
    Transform/modal-DFC cards have no top-level image_uris at all; each face
    is a separate physical side and needs its own hash.
    """
    if card.get("image_uris"):
        return [(0, card["image_uris"]["normal"])]
    return [
        (i, face["image_uris"]["normal"])
        for i, face in enumerate(card.get("card_faces") or [])
        if face.get("image_uris")
    ]


def card_records(card, prices_updated_at):
    """Flatten a raw Scryfall card into one record per scannable face."""
    return [
        {
            "scryfall_id": card["id"],
            "face_index": face_index,
            "oracle_id": card.get("oracle_id")
            or (card.get("card_faces") or [{}])[0].get("oracle_id"),
            "name": card["name"],
            "set": card["set"],
            "collector_number": card["collector_number"],
            "layout": card.get("layout"),
            "finishes": card.get("finishes", []),
            "image_url": image_url,
            "prices": card.get("prices", {}),
            "prices_updated_at": prices_updated_at,
        }
        for face_index, image_url in image_targets(card)
    ]


def _bulk_entry():
    response = SESSION.get(f"{BASE_URL}/bulk-data", timeout=10)
    response.raise_for_status()
    entry = next(
        (i for i in response.json()["data"] if i.get("type") == "default_cards"),
        None,
    )
    if entry is None:
        raise ValueError("Scryfall's default_cards bulk dataset was not found.")
    return entry


def _cached_bulk_file(entry):
    """Download the bulk file once per Scryfall snapshot and cache it on disk."""
    BULK_DIR.mkdir(parents=True, exist_ok=True)
    uri = entry.get("jsonl_download_uri") or entry.get("download_uri")
    if not uri:
        raise ValueError("Scryfall bulk metadata has no download URL.")

    stamp = "".join(c for c in entry["updated_at"] if c.isdigit())[:14]
    suffix = ".jsonl" if entry.get("jsonl_download_uri") else ".json"
    path = BULK_DIR / f"default_cards_{stamp}{suffix}"

    if not path.exists():
        size = entry.get("size")
        size_note = f" ({size / 1e6:.0f} MB)" if size else ""
        print(f"Downloading bulk data{size_note}...")
        tmp = path.with_name(path.name + ".tmp")
        with SESSION.get(uri, timeout=300, stream=True) as r:
            r.raise_for_status()
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    f.write(chunk)
        tmp.replace(path)
        for old in BULK_DIR.glob("default_cards_*"):
            if old != path:
                old.unlink(missing_ok=True)
    else:
        print(f"Using cached bulk file {path.name}")

    return path


def _iter_bulk_cards(path):
    # Peek at the magic bytes instead of reading the whole file.
    with open(path, "rb") as probe:
        gzipped = probe.read(2) == b"\x1f\x8b"
    opener = gzip.open if gzipped else open

    with opener(path, "rb") as f:
        if path.suffix == ".jsonl":
            for line in f:
                if line.strip():
                    yield json.loads(line)
        else:
            yield from json.load(f)


def get_bulk_metadata(set_code=None):
    """Return (records, snapshot_timestamp) with one record per scannable face.

    Digital-only printings and non-card layouts are always excluded.
    """
    entry = _bulk_entry()
    path = _cached_bulk_file(entry)
    updated_at = entry["updated_at"]

    records, skipped = [], 0
    for card in _iter_bulk_cards(path):
        if set_code and card.get("set", "").lower() != set_code:
            continue
        if card.get("digital") or card.get("oversized"):
            skipped += 1
            continue
        if card.get("layout") in SKIP_LAYOUTS:
            skipped += 1
            continue
        records.extend(card_records(card, updated_at))

    print(f"Bulk snapshot {updated_at}: {len(records)} faces "
          f"({skipped} cards skipped as digital/token/non-standard).")
    if not records:
        raise ValueError(f"No cards found for set code '{set_code}'.")
    return records, updated_at


def fetch_prices(scryfall_ids, batch_size=75, delay=0.1):
    """Refresh prices for specific cards via POST /cards/collection.

    Use this for a user's collection. A full-database refresh should re-read
    the bulk file instead.
    """
    ids = list(dict.fromkeys(scryfall_ids))
    prices = {}
    for start in range(0, len(ids), batch_size):
        batch = ids[start:start + batch_size]
        response = SESSION.post(
            f"{BASE_URL}/cards/collection",
            json={"identifiers": [{"id": i} for i in batch]},
            timeout=30,
        )
        response.raise_for_status()
        for card in response.json()["data"]:
            prices[card["id"]] = card.get("prices", {})
        time.sleep(delay)
    return prices


def get_card_by_id(scryfall_id):
    response = SESSION.get(f"{BASE_URL}/cards/{scryfall_id}", timeout=10)
    response.raise_for_status()
    return response.json()


def get_card_by_set_number(set_code, collector_number):
    response = SESSION.get(
        f"{BASE_URL}/cards/{set_code}/{collector_number}", timeout=10
    )
    response.raise_for_status()
    return response.json()


def get_card_price(scryfall_id, foil=False):
    prices = get_card_by_id(scryfall_id)["prices"]
    return prices.get("usd_foil") if foil else prices.get("usd")