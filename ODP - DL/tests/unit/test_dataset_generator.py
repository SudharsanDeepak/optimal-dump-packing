"""
Unit tests for the Dataset_Generator.

Verifies directory structure creation, class labels in filenames/dirs,
split counts, and image resolution.

Requirements: 1.1
"""

import math
import os
import tempfile

import pytest
from PIL import Image


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def small_dataset(tmp_path_factory):
    """Generate a small dataset once for all unit tests in this module."""
    from odp.data.dataset_generator import generate_dataset

    tmp = tmp_path_factory.mktemp("dataset")
    generate_dataset(
        output_dir=str(tmp),
        num_images_per_class=10,
        split_ratio=(0.70, 0.15, 0.15),
        image_size=(224, 224),
    )
    return str(tmp)


# ---------------------------------------------------------------------------
# Directory structure (Req 1.1)
# ---------------------------------------------------------------------------

def test_directory_structure_created(small_dataset):
    """All six split/class directories must exist (train/val/test × empty/filled)."""
    for split in ("train", "val", "test"):
        for cls in ("empty", "filled"):
            path = os.path.join(small_dataset, split, cls)
            assert os.path.isdir(path), f"Missing directory: {path}"


# ---------------------------------------------------------------------------
# Class labels in filenames / directories (Req 1.1)
# ---------------------------------------------------------------------------

def test_class_labels_in_filenames_or_dirs(small_dataset):
    """Images must be placed in the correct class subdirectory and have matching filename prefix."""
    for split in ("train", "val", "test"):
        for cls in ("empty", "filled"):
            folder = os.path.join(small_dataset, split, cls)
            assert os.path.isdir(folder), f"Missing directory: {folder}"
            files = [f for f in os.listdir(folder) if f.endswith(".jpg")]
            for fname in files:
                assert fname.startswith(f"{cls}_"), (
                    f"File '{fname}' in {split}/{cls}/ does not start with '{cls}_'"
                )


# ---------------------------------------------------------------------------
# Total image count per class
# ---------------------------------------------------------------------------

def test_total_images_per_class(small_dataset):
    """Total images across all splits must equal num_images_per_class."""
    for cls in ("empty", "filled"):
        total = sum(
            len([f for f in os.listdir(os.path.join(small_dataset, split, cls))
                 if f.endswith(".jpg")])
            for split in ("train", "val", "test")
        )
        assert total == 10, f"Expected 10 images for {cls}, got {total}"


# ---------------------------------------------------------------------------
# Default split ratio 70/15/15 (Req 1.6)
# ---------------------------------------------------------------------------

def test_default_split_counts(small_dataset):
    """With 10 images and 70/15/15 split: train=7, val=1, test=2."""
    expected = {"train": 7, "val": 1, "test": 2}
    for cls in ("empty", "filled"):
        for split, count in expected.items():
            folder = os.path.join(small_dataset, split, cls)
            actual = len([f for f in os.listdir(folder) if f.endswith(".jpg")])
            assert actual == count, (
                f"{split}/{cls}: expected {count}, got {actual}"
            )


# ---------------------------------------------------------------------------
# Image resolution >= 224x224 (Req 1.5)
# ---------------------------------------------------------------------------

def test_image_resolution(small_dataset):
    """Every generated image must be at least 224x224."""
    for split in ("train", "val", "test"):
        for cls in ("empty", "filled"):
            folder = os.path.join(small_dataset, split, cls)
            for fname in os.listdir(folder):
                if fname.endswith(".jpg"):
                    img = Image.open(os.path.join(folder, fname))
                    w, h = img.size
                    img.close()
                    assert w >= 224 and h >= 224, (
                        f"{split}/{cls}/{fname}: size {w}x{h} < 224x224"
                    )


# ---------------------------------------------------------------------------
# Validation errors
# ---------------------------------------------------------------------------

def test_invalid_split_ratio_raises():
    from odp.data.dataset_generator import generate_dataset

    with tempfile.TemporaryDirectory() as tmp:
        with pytest.raises(ValueError, match="sum to 1.0"):
            generate_dataset(tmp, num_images_per_class=5,
                             split_ratio=(0.5, 0.3, 0.3))


def test_image_size_too_small_raises():
    from odp.data.dataset_generator import generate_dataset

    with tempfile.TemporaryDirectory() as tmp:
        with pytest.raises(ValueError, match="224"):
            generate_dataset(tmp, num_images_per_class=2,
                             image_size=(100, 100))


# ---------------------------------------------------------------------------
# Larger image size is respected
# ---------------------------------------------------------------------------

def test_larger_image_size():
    from odp.data.dataset_generator import generate_dataset

    with tempfile.TemporaryDirectory() as tmp:
        generate_dataset(tmp, num_images_per_class=2,
                         split_ratio=(0.5, 0.25, 0.25),
                         image_size=(256, 256))
        folder = os.path.join(tmp, "train", "empty")
        for fname in os.listdir(folder):
            if fname.endswith(".jpg"):
                img = Image.open(os.path.join(folder, fname))
                assert img.size == (256, 256)
                img.close()
