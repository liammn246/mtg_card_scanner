import numpy as np
import json
from functools import lru_cache
from pathlib import Path
from PIL import Image

from services.embedding_service import phash

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CODE_DIR = Path(__file__).resolve().parent
IMAGE_DIR = CODE_DIR / "images"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


@lru_cache(maxsize=1)
def load_database():
    # TEMPORARILY USING LOTR
    """Load perceptual hashes and their aligned metadata once per run."""
    hashes = np.load(CODE_DIR / "data" / "card_hashes_ltr.npy")
    with open(CODE_DIR / "data" / "card_metadata_ltr.json", "r") as f:
        metadata = json.load(f)
    return hashes, metadata


def recognize_card(image_path, top_k=5):

    # Load database hashes
    hashes, metadata = load_database()

    # Load photograph
    image_path = Path(image_path)
    if not image_path.is_absolute() and not image_path.exists():
        image_path = Path(__file__).resolve().parent / image_path
    image = Image.open(image_path).convert("RGB")

    # PIL images are RGB; phash expects an OpenCV-style BGR array.
    bgr_image = np.asarray(image)[:, :, ::-1].copy()
    query_hash = phash(bgr=bgr_image)

    # Hamming distance counts differing bits; lower means more similar.
    distances = np.unpackbits(np.bitwise_xor(hashes, query_hash), axis=1).sum(axis=1)

    # Find the hashes with the fewest differing bits.
    top_indices = np.argsort(distances)[:top_k]

    results = []

    for index in top_indices:
        card = metadata[int(index)]

        results.append({
            "name": card["name"],
            "set": card["set"],
            "collector_number": card["collector_number"],
            "similarity": float(1 - distances[index] / (query_hash.size * 8))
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