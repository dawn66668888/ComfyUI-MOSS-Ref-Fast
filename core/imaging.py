"""Image and mask preparation helpers for MOSS Ref Fast."""
from __future__ import annotations

import math

import numpy as np

TOKEN = 16
REF_MAX_PIXELS = 524_288  # 0.5 MP default
MASK_THRESHOLD = 0.5
OPAQUE_FROM = 250


def _resample():
    from PIL import Image
    return getattr(Image, "Resampling", Image).LANCZOS


def ref_size(width: int, height: int, max_pixels: int = REF_MAX_PIXELS) -> tuple[int, int]:
    s0 = min(1.0, math.sqrt(max_pixels / max(1, width * height)))
    return max(TOKEN, int(width * s0) // TOKEN * TOKEN), max(TOKEN, int(height * s0) // TOKEN * TOKEN)


def fit_ref(img, max_pixels: int = REF_MAX_PIXELS):
    w, h = img.size
    rw, rh = ref_size(w, h, max_pixels)
    s = max(rw / w, rh / h)
    nw, nh = max(rw, int(math.ceil(w * s))), max(rh, int(math.ceil(h * s)))
    im = img.resize((nw, nh), _resample())
    x0, y0 = (nw - rw) // 2, (nh - rh) // 2
    box = (x0, y0, x0 + rw, y0 + rh)
    return im.crop(box), (nw, nh) + box


def fit_mask(alpha: np.ndarray, size: tuple, box: tuple) -> np.ndarray:
    from PIL import Image
    im = Image.fromarray(np.asarray(alpha, dtype=np.uint8))
    return np.asarray(im.resize(size, _resample()).crop(box), dtype=np.float32) / 255.0


def grid(width: int, height: int) -> tuple[int, int]:
    return height // TOKEN, width // TOKEN


def token_mask_from_pixels(mask: np.ndarray, thr: float = MASK_THRESHOLD) -> np.ndarray:
    H, W = mask.shape
    th, tw = H // TOKEN, W // TOKEN
    m = np.asarray(mask, dtype=np.float64)[: th * TOKEN, : tw * TOKEN].reshape(th, TOKEN, tw, TOKEN).mean((1, 3))
    return (m >= thr).reshape(-1)


def pixels(img) -> np.ndarray:
    return np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0


def image_to_pil(image: np.ndarray):
    from PIL import Image
    return Image.fromarray(
        np.clip(np.round(np.asarray(image, dtype=np.float32)[:, :, :3] * 255.0), 0, 255).astype(np.uint8),
        "RGB",
    )


def alpha_from_mask(mask, size: tuple):
    if mask is None:
        return None, ""
    m = np.asarray(mask, dtype=np.float32)
    if m.ndim == 3:
        m = m[0]
    if tuple(m.shape) != (size[1], size[0]):
        blank = m.size <= 64 * 64 and float(np.abs(m).max()) == 0.0
        return None, "" if blank else f"mask {m.shape[1]}x{m.shape[0]} does not match {size[0]}x{size[1]}: ignored"
    alpha = np.clip(np.round((1.0 - m) * 255.0), 0, 255).astype(np.uint8)
    return (alpha, "") if alpha.min() < OPAQUE_FROM else (None, "")


def whiten_transparent(rgb, alpha: np.ndarray):
    from PIL import Image
    a = np.asarray(rgb, dtype=np.uint8)
    hole = np.asarray(alpha) == 0
    if not hole.any():
        return rgb
    a = a.copy()
    a[hole] = 255
    return Image.fromarray(a, "RGB")
