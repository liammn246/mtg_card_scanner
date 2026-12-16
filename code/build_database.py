import requests
import numpy as np
import json
import argparse
import hashlib
import re
from pathlib import Path
from services.scryfall_services import HEADERS, get_bulk_card_data
from PIL import Image
from io import BytesIO
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

CODE_DIR = Path(__file__).resolve().parent
DATA_DIR = CODE_DIR / "data"
IMAGE_CACHE_DIR = DATA_DIR / "image_cache"

IMAGE_SESSION = requests.Session()
IMAGE_SESSION.headers.update({**HEADERS, "Accept": "image/*"})
IMAGE_RETRY = Retry(
    total=5,
    backoff_factor=1,
    status_forcelist=(429, 500, 502, 503, 504),
    allowed_methods=frozenset({"GET"}),
)
IMAGE_ADAPTER = HTTPAdapter(max_retries=IMAGE_RETRY)
IMAGE_SESSION.mount("https://", IMAGE_ADAPTER)
IMAGE_SESSION.mount("http://", IMAGE_ADAPTER)


def database_paths(set_code=None):
    """Return database output paths, keeping set-specific builds separate."""
    suffix = f"_{set_code}" if set_code else ""
    return (
        DATA_DIR / f"card_hashes{suffix}.npy",
        DATA_DIR / f"card_metadata{suffix}.json",
        DATA_DIR / f"failed_cards{suffix}.json",
    )


def download_image(image_url, card_id):
    """Return a cached image or download and cache it with automatic retries."""
    IMAGE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_key = hashlib.sha256(
        f"{card_id}:{image_url}".encode("utf-8")
    ).hexdigest()
    image_path = IMAGE_CACHE_DIR / f"{cache_key}.jpg"

    if image_path.exists():
        try:
            with Image.open(image_path) as cached_image:
                return cached_image.convert("RGB")
        except OSError:
            # Discard partial/corrupt cache entries so they can be downloaded again.
            image_path.unlink(missing_ok=True)

    with IMAGE_SESSION.get(image_url, timeout=30) as response:
        response.raise_for_status()
        image = Image.open(BytesIO(response.content)).convert("RGB")

    temporary_path = image_path.with_suffix(".tmp")
    image.save(temporary_path, format="JPEG")
    temporary_path.replace(image_path)
    return image


def build_database(update_hashes=True, retry_failed=False, set_code=None):
    """Build perceptual hashes, or refresh prices without rebuilding them.

    When ``update_hashes`` is false, refreshes the prices in the existing
    metadata while preserving its order and contents so it stays aligned with
    the existing hash array. When ``retry_failed`` is true, only retries card
    IDs recorded in ``failed_cards.json`` and appends successful hashes. When
    ``set_code`` is provided, only cards from that set are processed.
    """

    if retry_failed and not update_hashes:
        raise ValueError(
            "retry_failed cannot be combined with update_hashes=False."
        )

    all_bulk_cards = get_bulk_card_data()
    bulk_cards = all_bulk_cards
    if set_code is not None:
        set_code = set_code.strip().lower()
        if not set_code:
            set_code = None
        else:
            if not re.fullmatch(r"[a-z0-9-]+", set_code):
                raise ValueError(
                    "Set code may contain only letters, numbers, and hyphens."
                )
            bulk_cards = [
                card for card in bulk_cards
                if card.get("set", "").lower() == set_code
            ]
            if not bulk_cards:
                raise ValueError(f"No cards found for set code '{set_code}'.")
            print(f"Selected set {set_code.upper()}: {len(bulk_cards)} cards.")

    hashes_path, metadata_path, failed_cards_path = database_paths(set_code)

    if not update_hashes:
        with open(metadata_path, "r") as f:
            metadata = json.load(f)

        prices_by_id = {
            card["scryfall_id"]: card.get("prices", {})
            for card in bulk_cards
        }
        for card in metadata:
            if card["scryfall_id"] in prices_by_id:
                card["prices"] = prices_by_id[card["scryfall_id"]]

        return None, metadata

    # Import lazily so a metadata-only refresh avoids loading image-processing code.
    from services.embedding_service import phash

    if retry_failed:
        if not hashes_path.exists() or not metadata_path.exists():
            raise FileNotFoundError(
                "Cannot retry failed cards before card_hashes.npy and "
                "card_metadata.json have been built."
            )

        hashes = list(np.load(hashes_path))
        with open(metadata_path, "r") as f:
            metadata = json.load(f)
        if len(hashes) != len(metadata):
            raise ValueError("Existing hashes and metadata are not aligned.")

        with open(failed_cards_path, "r") as f:
            previous_failures = json.load(f)
        existing_ids = {card["scryfall_id"] for card in metadata}
        cards_by_id = {card["scryfall_id"]: card for card in all_bulk_cards}
        retry_ids = set()
        for failure in previous_failures:
            card_id = failure.get("scryfall_id")
            card = cards_by_id.get(card_id)
            card_set = card.get("set") if card else failure.get("set")
            if card_id in existing_ids:
                continue
            if set_code and card_set and card_set.lower() != set_code:
                continue
            if card is not None:
                retry_ids.add(card_id)

        cards_to_process = [
            card for card in bulk_cards if card["scryfall_id"] in retry_ids
        ]
        failed_cards = [
            {
                **failure,
                "error": "Card ID not present in current bulk data",
            }
            for failure in previous_failures
            if failure.get("scryfall_id") not in existing_ids
            and failure.get("scryfall_id") not in cards_by_id
        ]
        if set_code:
            failed_cards.extend(
                failure
                for failure in previous_failures
                if failure.get("scryfall_id") not in existing_ids
                and failure.get("scryfall_id") in cards_by_id
                and cards_by_id[failure["scryfall_id"]].get("set", "").lower()
                != set_code
            )
        print(f"Retrying {len(cards_to_process)} previously failed cards...")
    else:
        hashes = []
        metadata = []
        failed_cards = []
        cards_to_process = bulk_cards

    for index, card in enumerate(cards_to_process, start=1):
        image_url = card.get("image_url")
        if not image_url:
            failed_cards.append({
                "scryfall_id": card.get("scryfall_id"),
                "name": card.get("name"),
                "set": card.get("set"),
                "error": "No image URL available",
            })
        else:
            try:
                image = download_image(image_url, card["scryfall_id"])
                # PIL images are RGB; phash expects an OpenCV-style BGR array.
                bgr_image = np.asarray(image)[:, :, ::-1].copy()
                image_hash = phash(bgr=bgr_image)
                hashes.append(image_hash)

                metadata.append({
                    "scryfall_id": card["scryfall_id"],
                    "name": card["name"],
                    "set": card["set"],
                    "collector_number": card["collector_number"],
                    "image_url": image_url,
                    "prices": card.get("prices", {}),
                })

            except Exception as e:
                print(f"Failed to process {card.get('name')}: {e}")
                failed_cards.append({
                    "scryfall_id": card.get("scryfall_id"),
                    "name": card.get("name"),
                    "set": card.get("set"),
                    "error": str(e),
                })

        if index % 100 == 0 or index == len(cards_to_process):
            print(f"Processed {index}/{len(cards_to_process)} cards...")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(failed_cards_path, "w") as f:
        json.dump(failed_cards, f, indent=4)
    print(
        f"Build finished: {len(metadata)} hashes available; "
        f"{len(failed_cards)} cards still failed."
    )

    hashes = np.asarray(hashes, dtype=np.uint8)

    return hashes, metadata

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Build or refresh the card database."
    )
    run_mode = parser.add_mutually_exclusive_group()
    run_mode.add_argument(
        "--metadata-only",
        action="store_true",
        help="Refresh card prices without downloading images or rebuilding hashes.",
    )
    run_mode.add_argument(
        "--retry-failed",
        action="store_true",
        help="Retry only cards listed in failed_cards.json and append successful hashes.",
    )
    parser.add_argument(
        "--set",
        dest="set_code",
        help="Only process cards from this set code (for example: ltr).",
    )
    args = parser.parse_args()

    hashes, metadata = build_database(
        update_hashes=not args.metadata_only,
        retry_failed=args.retry_failed,
        set_code=args.set_code,
    )
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    hashes_path, metadata_path, _ = database_paths(
        args.set_code.strip().lower() if args.set_code else None
    )
    if hashes is not None:
        np.save(hashes_path, hashes)
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=4)
