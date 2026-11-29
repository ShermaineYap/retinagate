"""Non-deep baseline: simple colour, contrast and sharpness statistics.

Used to measure how much the pretrained backbone adds over features a
classical pipeline could compute. ~60 numbers per image.
"""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image


def handcrafted_features(img: Image.Image) -> np.ndarray:
    arr = np.asarray(img.convert("RGB")).astype(np.float32)
    mask = arr[..., 0] > 15
    if mask.sum() < 100:
        mask = np.ones(mask.shape, bool)
    feats = []
    for c in range(3):
        v = arr[..., c][mask]
        feats += [v.mean(), v.std(), *np.percentile(v, [5, 25, 50, 75, 95])]
    g = arr[..., 1]
    hist, _ = np.histogram(g[mask], bins=16, range=(0, 255), density=True)
    feats += hist.tolist()
    g8 = g.astype(np.uint8)
    lap = cv2.Laplacian(g8, cv2.CV_32F)
    feats.append(float(lap[mask].var()))                       # sharpness
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(g8).astype(np.float32)
    feats += [clahe[mask].mean(), clahe[mask].std()]
    edges = cv2.Canny(g8, 30, 90) > 0
    feats.append(float(edges[mask].mean()))                    # edge density
    bright = (clahe > np.percentile(clahe[mask], 99.5)) & mask
    feats.append(float(bright.mean()))                         # bright-lesion proxy
    blackhat = cv2.morphologyEx(g8, cv2.MORPH_BLACKHAT, np.ones((15, 15), np.uint8))
    feats += [float(blackhat[mask].mean()), float((blackhat[mask] > 20).mean())]  # dark-lesion proxy
    feats.append(float(mask.mean()))                           # field-of-view fraction
    return np.asarray(feats, dtype=np.float32)
