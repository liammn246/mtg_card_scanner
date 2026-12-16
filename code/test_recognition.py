"""Manual recognition and image-robustness checks for the card database."""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from build_database import RateLimiter, database_paths, load_image
from services.embedding_service import phash, search

CODE_DIR = Path(__file__).resolve().parent
IMAGE_DIR = CODE_DIR / "images"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
DEFAULT_SET_CODE = "ltr"
DEFAULT_SAMPLE_STRIDE = 120
DISTORTIONS = (
    ("clean", {}),
    ("blur", {"blur": 5}),
    ("jpeg40", {"jpeg": 40}),
    ("rot2", {"angle": 2}),
    ("crop3%", {"scale": 1.03}),
)


@lru_cache(maxsize=1)
def load_database(set_code=DEFAULT_SET_CODE):
    """Load hashes and their aligned metadata for the selected set."""
    paths = database_paths(set_code)
    hashes = np.load(paths["hashes"])
    with open(paths["metadata"], "r") as metadata_file:
        metadata = json.load(metadata_file)

    if len(hashes) != len(metadata):
        raise ValueError(
            f"Database is misaligned: {len(hashes)} hashes and "
            f"{len(metadata)} metadata records."
        )
    return hashes, metadata


def recognize_card(image_path, top_k=5):
    """Return the closest database records for a photograph."""
    hashes, metadata = load_database()

    image_path = Path(image_path)
    if not image_path.is_absolute() and not image_path.exists():
        image_path = CODE_DIR / image_path
    image = Image.open(image_path).convert("RGB")

    # PIL images are RGB; phash expects an OpenCV-style BGR array.
    bgr_image = np.asarray(image)[:, :, ::-1].copy()
    query_hash = phash(bgr=bgr_image)

    # Hamming distance counts differing bits; lower means more similar.
    distances = np.unpackbits(
        np.bitwise_xor(hashes, query_hash), axis=1
    ).sum(axis=1)
    top_indices = np.argsort(distances)[:top_k]

    return [
        {
            "name": metadata[int(index)]["name"],
            "set": metadata[int(index)]["set"],
            "collector_number": metadata[int(index)]["collector_number"],
            "similarity": float(
                1 - distances[index] / (query_hash.size * 8)
            ),
        }
        for index in top_indices
    ]


def distort_image(image, blur=0, jpeg=0, angle=0, scale=1.0):
    """Apply selected scan-like distortions to a BGR image."""
    height, width = image.shape[:2]
    if angle or scale != 1.0:
        matrix = cv2.getRotationMatrix2D(
            (width / 2, height / 2), angle, scale
        )
        image = cv2.warpAffine(
            image,
            matrix,
            (width, height),
            borderMode=cv2.BORDER_REPLICATE,
        )
    if blur:
        kernel_size = blur | 1
        image = cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)
    if jpeg:
        encoded = cv2.imencode(
            ".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, jpeg]
        )[1]
        image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    return image


def run_recognition_tests():
    """Run recognition against the local sample photographs."""
    if not IMAGE_DIR.exists():
        print(f"Image directory not found: {IMAGE_DIR}")
        return

    image_paths = sorted(
        path for path in IMAGE_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_paths:
        print(f"No supported image files found in {IMAGE_DIR}")
        return

    for image_path in image_paths:
        print(f"\nResults for {image_path.name}:")
        try:
            results = recognize_card(image_path)
            for rank, card in enumerate(results, start=1):
                print(
                    f"{rank}. {card['name']} ({card['set']}) "
                    f"#{card['collector_number']} "
                    f"| Similarity: {card['similarity']:.4f}"
                )
        except Exception as exc:
            print(f"Failed to recognize {image_path.name}: {exc}")


def run_distortion_tests(sample_stride=DEFAULT_SAMPLE_STRIDE):
    """Measure hash distances for clean and distorted database images."""
    if sample_stride < 1:
        raise ValueError("sample_stride must be at least 1.")

    hashes, metadata = load_database()
    if not metadata:
        print("The selected card database is empty.")
        return

    limiter = RateLimiter(0)
    for index in range(0, len(metadata), sample_stride):
        card = metadata[index]
        try:
            image = load_image(card["image_url"], limiter)
            bgr_image = np.asarray(image)[:, :, ::-1].copy()
            base_image = cv2.resize(bgr_image, (488, 680))
        except Exception as exc:
            print(f"Failed to load {card['name']}: {exc}")
            continue

        for label, distortion_options in DISTORTIONS:
            distorted = distort_image(base_image, **distortion_options)
            query_hash = phash(distorted)
            nearest = search(query_hash, hashes, k=1)
            if not nearest:
                print("The selected card database is empty.")
                return
            distance = nearest[0][1]
            print(f"{card['name'][:28]:30s} {label:8s} d={distance}")


def main():
    parser = argparse.ArgumentParser(
        description="Run card recognition and image-distortion checks."
    )
    parser.add_argument(
        "--mode",
        choices=("recognition", "distortion", "all"),
        default="distortion",
        help="Test local photos, distort database images, or run both.",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=DEFAULT_SAMPLE_STRIDE,
        help="Sample every Nth metadata row for distortion checks.",
    )
    args = parser.parse_args()

    if args.mode in ("recognition", "all"):
        run_recognition_tests()
    if args.mode in ("distortion", "all"):
        run_distortion_tests(args.stride)


if __name__ == "__main__":
    main()
