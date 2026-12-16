"""Perceptual hashing and Hamming search.

The same phash() must be used when building the database and when scanning,
including identical resize and colour conversion, or distances are meaningless.
"""

import cv2
import numpy as np

HASH_SIZE = 16          # 16x16 DCT block -> 256 bits
HIGH_FREQ_FACTOR = 4    # resize to 64x64 before the DCT
HASH_BYTES = HASH_SIZE * HASH_SIZE // 8

_POPCOUNT = np.unpackbits(
    np.arange(256, dtype=np.uint8)[:, None], axis=1
).sum(1).astype(np.uint16)


def phash(bgr, hash_size=HASH_SIZE, hf=HIGH_FREQ_FACTOR):
    """Return a 32-byte perceptual hash of a BGR image."""
    n = hash_size * hf
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (n, n), interpolation=cv2.INTER_AREA)
    dct = cv2.dct(np.float32(gray) / 255.0)[:hash_size, :hash_size]
    # Median excludes the DC term, which is always the largest coefficient and
    # would otherwise drag the threshold. Bit 0 is therefore always 1; that
    # costs one bit of 256 and is harmless as long as both sides agree.
    median = np.median(dct[1:, 1:])
    return np.packbits(dct > median)


def hamming(query, database):
    """Hamming distance from one 32-byte hash to every row of (N, 32)."""
    return _POPCOUNT[database ^ query].sum(1)


def search(query, database, k=5):
    """Return [(index, distance)] for the k nearest hashes, ascending."""
    distances = hamming(query, database)
    k = min(k, len(distances))
    idx = np.argpartition(distances, k - 1)[:k]
    idx = idx[np.argsort(distances[idx])]
    return list(zip(idx.tolist(), distances[idx].tolist()))