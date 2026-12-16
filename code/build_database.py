import requests
import numpy as np
import json
from pathlib import Path
from services.scryfall_services import HEADERS, get_bulk_card_data
from services.embedding_service import generate_embedding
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

def build_database():
    """Build card embeddings and corresponding metadata."""

    bulk_cards = get_bulk_card_data()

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
            })

        except Exception as e:
            print(f"Failed to process {card.get('name')}: {e}")

    embeddings = np.asarray(embeddings, dtype=np.float32)

    return embeddings, metadata

if __name__ == "__main__":
    embeddings, metadata = build_database()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    np.save(DATA_DIR / "card_embeddings.npy", embeddings)
    with open(DATA_DIR / "card_metadata.json", "w") as f:
        json.dump(metadata, f, indent=4)