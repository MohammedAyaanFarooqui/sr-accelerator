from pathlib import Path

import numpy as np
from PIL import Image

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


def list_images(folder):
    return sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in IMG_EXTS)


def load_y(path):
    """Load an image and return only its brightness (Y) channel as uint8, shape (H, W)."""
    img = Image.open(path).convert("YCbCr")
    y, _, _ = img.split()
    return np.array(y, dtype=np.uint8)


def crop_to_even(y, scale=2):
    """Trim rows/columns so height and width divide evenly by the scale."""
    h, w = y.shape
    return y[: h - h % scale, : w - w % scale]


def downscale(y, scale=2):
    h, w = y.shape
    small = Image.fromarray(y).resize((w // scale, h // scale), Image.BICUBIC)
    return np.array(small, dtype=np.uint8)


def bicubic_upscale(y_lr, scale=2):
    h, w = y_lr.shape
    big = Image.fromarray(y_lr).resize((w * scale, h * scale), Image.BICUBIC)
    return np.array(big, dtype=np.uint8)