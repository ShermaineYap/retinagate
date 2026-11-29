"""Fundus image preprocessing: crop to the retinal disc, pad to square, resize.

Deliberately simple and dataset-agnostic: the same function is applied to every
dataset (train and external test) and to images uploaded in the demo app.
"""
from __future__ import annotations

import io

import numpy as np
from PIL import Image

DEFAULT_SIZE = 448


def crop_to_disc(img: Image.Image, threshold: int = 15) -> Image.Image:
    """Crop away the black border around the circular field of view.

    A pixel belongs to the retina if its red channel is above `threshold`
    (the border of fundus photos is near-black). If too little of the image
    passes the threshold (e.g. a very dark, ungradable photo) the image is
    returned unchanged, so the gradability model still sees it.
    """
    arr = np.asarray(img.convert("RGB"))
    mask = arr[..., 0] > threshold
    if mask.mean() < 0.05:
        return img.convert("RGB")
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    y0, y1, x0, x1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    return Image.fromarray(arr[y0:y1, x0:x1])


def pad_to_square(img: Image.Image) -> Image.Image:
    w, h = img.size
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), (0, 0, 0))
    canvas.paste(img, ((side - w) // 2, (side - h) // 2))
    return canvas


def preprocess(img: Image.Image, size: int = DEFAULT_SIZE) -> Image.Image:
    """Full preprocessing used everywhere: crop -> square -> resize."""
    img = pad_to_square(crop_to_disc(img))
    return img.resize((size, size), Image.BICUBIC)


def standardize(img: Image.Image, size: int = DEFAULT_SIZE) -> Image.Image:
    """Exactly what every training and test image went through: preprocess, then
    store as JPEG quality 93 (scripts/download_preprocess.py), then decode.

    The JPEG step matters: the model's score moves noticeably without it
    (see results/ROBUSTNESS.md), so inference reproduces it.
    """
    buf = io.BytesIO()
    preprocess(img, size).save(buf, format="JPEG", quality=93)
    buf.seek(0)
    return Image.open(buf).convert("RGB")
