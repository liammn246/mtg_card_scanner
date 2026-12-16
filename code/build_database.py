import requests
import numpy as np
import json
import argparse
from pathlib import Path
from services.scryfall_services import HEADERS, get_bulk_card_data
from PIL import Image
from io import BytesIO

CODE_DIR = Path(__file__).resolve().parent
DATA_DIR = CODE_DIR / "data"

def download_image(image_url):
    image_headers = {**HEADERS, "Accept": "image/*"}
    response = requests.get(image_url, headers=image_headers, timeout=15)
    response.raise_for_status()

    image = Image.open(BytesIO(response.content))

    return image.convert("RGB")

def build_database(update_embeddings=True):
    """Build embeddings, or refresh prices without rebuilding them.

    When ``update_embeddings`` is false, refreshes the prices in the existing
    metadata while preserving its order and contents so it stays aligned with
    the existing embedding array.
    """

    bulk_cards = get_bulk_card_data()

    if not update_embeddings:
        metadata_path = DATA_DIR / "card_metadata.json"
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

    # Import lazily so a metadata-only refresh does not initialize the model.
    from services.embedding_service import generate_embedding

    embeddings = []
    metadata = []

    for card in bulk_cards:
        image_url = card.get("image_url")
        if not image_url:
            continue
        try:
            image = download_image(image_url)
            embedding = generate_embedding(image)
            embeddings.append(embedding)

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

    embeddings = np.asarray(embeddings, dtype=np.float32)

    return embeddings, metadata

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Build or refresh the card database."
    )
    parser.add_argument(
        "--metadata-only",
        action="store_true",
        help="Refresh card prices without downloading images or rebuilding embeddings.",
    )
    args = parser.parse_args()

    embeddings, metadata = build_database(update_embeddings=not args.metadata_only)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if embeddings is not None:
        np.save(DATA_DIR / "card_embeddings.npy", embeddings)
    with open(DATA_DIR / "card_metadata.json", "w") as f:
        json.dump(metadata, f, indent=4)
