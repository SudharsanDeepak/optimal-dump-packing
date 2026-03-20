"""
Dataset generator for the Smart Dump Monitoring system.

Generates synthetic soil/rock/sand texture images for EMPTY and FILLED classes
with lighting variations and augmentations.
"""

import math
import os
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

# Lighting multipliers: morning=0.7, noon=1.0, evening=0.6
_LIGHTING_VARIANTS = [0.7, 1.0, 0.6]


def _generate_empty_texture(size: tuple, rng: random.Random) -> np.ndarray:
    """Soil/sand texture (brownish/yellowish noise) for EMPTY class."""
    w, h = size
    base_r = rng.randint(160, 210)
    base_g = rng.randint(120, 170)
    base_b = rng.randint(50, 100)

    noise = np.zeros((h, w, 3), dtype=np.float32)
    for octave in range(1, 5):
        scale = 2 ** octave
        sh = max(h // scale, 2)
        sw = max(w // scale, 2)
        layer = np.random.RandomState(rng.randint(0, 2**31)).rand(sh, sw, 3)
        ri = np.arange(h) * sh // h
        ci = np.arange(w) * sw // w
        noise += layer[np.ix_(ri, ci)] / octave

    noise = (noise - noise.min()) / (noise.max() - noise.min() + 1e-8)
    img = np.zeros((h, w, 3), dtype=np.float32)
    img[:, :, 0] = base_r + (noise[:, :, 0] - 0.5) * 60
    img[:, :, 1] = base_g + (noise[:, :, 1] - 0.5) * 50
    img[:, :, 2] = base_b + (noise[:, :, 2] - 0.5) * 40
    return np.clip(img, 0, 255).astype(np.uint8)


def _generate_filled_texture(size: tuple, rng: random.Random) -> np.ndarray:
    """Rock/gravel texture (darker, more varied) for FILLED class."""
    w, h = size
    base_r = rng.randint(60, 110)
    base_g = rng.randint(55, 100)
    base_b = rng.randint(50, 90)

    noise = np.zeros((h, w, 3), dtype=np.float32)
    for octave in range(1, 6):
        scale = 2 ** octave
        sh = max(h // scale, 2)
        sw = max(w // scale, 2)
        layer = np.random.RandomState(rng.randint(0, 2**31)).rand(sh, sw, 3)
        ri = np.arange(h) * sh // h
        ci = np.arange(w) * sw // w
        noise += layer[np.ix_(ri, ci)] / octave

    noise = (noise - noise.min()) / (noise.max() - noise.min() + 1e-8)
    contrast_mask = (noise[:, :, 0] > 0.6).astype(np.float32)

    img = np.zeros((h, w, 3), dtype=np.float32)
    img[:, :, 0] = base_r + (noise[:, :, 0] - 0.5) * 80 + contrast_mask * 30
    img[:, :, 1] = base_g + (noise[:, :, 1] - 0.5) * 70 + contrast_mask * 25
    img[:, :, 2] = base_b + (noise[:, :, 2] - 0.5) * 60 + contrast_mask * 20
    return np.clip(img, 0, 255).astype(np.uint8)


def _apply_lighting(image: Image.Image, multiplier: float) -> Image.Image:
    """Apply a brightness multiplier to simulate time-of-day lighting."""
    return ImageEnhance.Brightness(image).enhance(multiplier)


def _apply_augmentations(image: Image.Image, rng: random.Random) -> Image.Image:
    """Apply random augmentations: rotation, brightness, blur, noise, scaling."""
    # 1. Random rotation (0-360 degrees)
    angle = rng.uniform(0, 360)
    image = image.rotate(angle, resample=Image.BILINEAR, expand=False)

    # 2. Random brightness adjustment (+/-30%)
    image = ImageEnhance.Brightness(image).enhance(rng.uniform(0.7, 1.3))

    # 3. Random Gaussian blur (radius 0-2)
    blur_radius = rng.uniform(0, 2.0)
    if blur_radius > 0.3:
        image = image.filter(ImageFilter.GaussianBlur(radius=blur_radius))

    # 4. Noise injection
    arr = np.array(image, dtype=np.float32)
    noise_std = rng.uniform(0, 20)
    noise = np.random.RandomState(rng.randint(0, 2**31)).normal(0, noise_std, arr.shape)
    image = Image.fromarray(np.clip(arr + noise, 0, 255).astype(np.uint8))

    # 5. Random scaling (crop + resize back)
    scale = rng.uniform(0.8, 1.0)
    w, h = image.size
    new_w = max(int(w * scale), 1)
    new_h = max(int(h * scale), 1)
    left = rng.randint(0, w - new_w)
    top = rng.randint(0, h - new_h)
    image = image.crop((left, top, left + new_w, top + new_h))
    image = image.resize((w, h), resample=Image.BILINEAR)

    return image


def _make_dirs(output_dir: str) -> None:
    """Create the full dataset directory structure."""
    for split in ("train", "val", "test"):
        for cls in ("empty", "filled"):
            Path(output_dir, split, cls).mkdir(parents=True, exist_ok=True)


def _split_indices(n: int, split_ratio: tuple) -> tuple:
    """Return index ranges for train/val/test splits."""
    train_frac, val_frac, _ = split_ratio
    train_end = math.floor(n * train_frac)
    val_end = train_end + math.floor(n * val_frac)
    return range(0, train_end), range(train_end, val_end), range(val_end, n)


def generate_dataset(
    output_dir: str,
    num_images_per_class: int = 500,
    split_ratio: tuple = (0.70, 0.15, 0.15),
    image_size: tuple = (224, 224),
) -> None:
    """Generate a synthetic dataset for the ODP classifier.

    Creates dataset/{train,val,test}/{empty,filled}/ under output_dir and
    populates each split with synthetic texture images.

    Args:
        output_dir: Root directory for the dataset.
        num_images_per_class: Total images to generate per class.
        split_ratio: (train_frac, val_frac, test_frac) summing to 1.0.
        image_size: (width, height); must be >= 224x224.
    """
    if abs(sum(split_ratio) - 1.0) > 1e-6:
        raise ValueError(f"split_ratio must sum to 1.0, got {sum(split_ratio)}")

    w, h = image_size
    if w < 224 or h < 224:
        raise ValueError(f"image_size must be at least 224x224, got {image_size}")

    _make_dirs(output_dir)

    train_range, val_range, _ = _split_indices(num_images_per_class, split_ratio)

    def _split_for(idx: int) -> str:
        if idx in train_range:
            return "train"
        if idx in val_range:
            return "val"
        return "test"

    rng = random.Random(42)

    classes = {
        "empty": _generate_empty_texture,
        "filled": _generate_filled_texture,
    }

    for class_name, texture_fn in classes.items():
        for i in range(num_images_per_class):
            # Cycle through morning/noon/evening lighting
            lighting = _LIGHTING_VARIANTS[i % len(_LIGHTING_VARIANTS)]

            arr = texture_fn(image_size, rng)
            image = Image.fromarray(arr, mode="RGB")
            image = _apply_lighting(image, lighting)
            image = _apply_augmentations(image, rng)

            # Ensure final dimensions are correct
            if image.size != (w, h):
                image = image.resize((w, h), resample=Image.BILINEAR)

            split = _split_for(i)
            filename = f"{class_name}_{i + 1:04d}.jpg"
            dest = Path(output_dir, split, class_name, filename)
            image.save(str(dest), format="JPEG", quality=95)
