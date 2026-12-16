import cv2
import numpy as np

def phash(bgr, hash_size=16, hf=4):
    """
    Generates a perceptual hash for an image.
    Takes a BGR NumPy image, converts it to grayscale, resizes it to 64x64,
    then computes the DCT (Discrete Cosine Transform) to summarize broad
    visual patterns. The default settings produce a 256-bit (32-byte) hash.
    """
    n = hash_size * hf
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (n, n), interpolation=cv2.INTER_AREA)
    dct = cv2.dct(np.float32(gray) / 255.0)[:hash_size, :hash_size]
    median = np.median(dct)
    return np.packbits(dct > median).flatten()