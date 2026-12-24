from __future__ import annotations

from typing import Tuple

import numpy as np
from PIL import Image, ImageOps
from torchvision import transforms

CLASSES: list[str] = ["glioma", "meningioma", "notumor", "pituitary"]
DEFAULT_IMAGE_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_train_transforms(
    image_size: int = DEFAULT_IMAGE_SIZE,
    mean: list[float] | None = None,
    std: list[float] | None = None,
) -> transforms.Compose:
    """Training transforms tailored for 2D brain MRI JPEG slices."""
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=12),
            transforms.ColorJitter(brightness=0.12, contrast=0.12),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean or IMAGENET_MEAN, std=std or IMAGENET_STD),
        ]
    )


def get_eval_transforms(
    image_size: int = DEFAULT_IMAGE_SIZE,
    mean: list[float] | None = None,
    std: list[float] | None = None,
) -> transforms.Compose:
    """Deterministic validation/test/inference transforms."""
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean or IMAGENET_MEAN, std=std or IMAGENET_STD),
        ]
    )


def normalize_slice_to_uint8(arr: np.ndarray) -> np.ndarray:
    """Robustly window a 2D numeric MRI slice array to uint8 [0, 255]."""
    arr = np.asarray(arr, dtype=np.float32)
    if arr.size == 0:
        return np.zeros((1, 1), dtype=np.uint8)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    lo, hi = np.percentile(arr, [1, 99])
    if hi <= lo:
        lo, hi = float(arr.min()), float(arr.max())
    if hi <= lo:
        return np.zeros(arr.shape, dtype=np.uint8)
    scaled = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
    return (scaled * 255.0).astype(np.uint8)


def pil_to_rgb(image: Image.Image) -> Image.Image:
    """Convert any PIL image mode (grayscale/RGBA/palette/16-bit) cleanly to RGB."""
    image = ImageOps.exif_transpose(image)
    if image.mode in ("I;16", "I", "F"):
        arr = normalize_slice_to_uint8(np.array(image))
        image = Image.fromarray(arr, mode="L")
    if image.mode != "RGB":
        image = image.convert("RGB")
    return image


def compute_image_stats(image: Image.Image) -> Tuple[int, int]:
    """Return (width, height) of an image."""
    return image.size
