import numpy as np
import json
from functools import lru_cache
from pathlib import Path
from PIL import Image

from services.embedding_service import generate_embedding

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CODE_DIR = Path(__file__).resolve().parent
IMAGE_DIR = CODE_DIR / "images"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


@lru_cache(maxsize=1)
def load_database():
    """Load the embeddings and their aligned metadata once per run."""
    embeddings = np.load(CODE_DIR / "data" / "card_embeddings.npy")
    with open(CODE_DIR / "data" / "card_metadata.json", "r") as f:
        metadata = json.load(f)
    return embeddings, metadata


def recognize_card(image_path, top_k=5):

    # Load database embeddings
    embeddings, metadata = load_database()

    # Load photograph
    image_path = Path(image_path)
    if not image_path.is_absolute() and not image_path.exists():
        image_path = Path(__file__).resolve().parent / image_path
    image = Image.open(image_path).convert("RGB")

    # Generate embedding for photograph
    query_embedding = generate_embedding(image)

    # Calculate cosine similarity
    # Assumes all embeddings are L2-normalized
    similarities = embeddings @ query_embedding

    # Find top K matches
    top_indices = np.argsort(similarities)[::-1][:top_k]

    results = []

    for index in top_indices:
        card = metadata[int(index)]

        results.append({
            "name": card["name"],
            "set": card["set"],
            "collector_number": card["collector_number"],
            "similarity": float(similarities[index])
        })

    return results


if __name__ == "__main__":
    image_paths = sorted(
        path for path in IMAGE_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )

    if not image_paths:
        print(f"No supported image files found in {IMAGE_DIR}")

    for image_path in image_paths:
        print(f"\nResults for {image_path.name}:")
        try:
            results = recognize_card(image_path)
            for rank, card in enumerate(results, start=1):
                print(
                    f"{rank}. {card['name']} "
                    f"({card['set']}) "
                    f"#{card['collector_number']} "
                    f"| Similarity: {card['similarity']:.4f}"
                )
        except Exception as e:
            print(f"Failed to recognize {image_path.name}: {e}")