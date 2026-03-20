"""
Property-based tests for the Dataset_Generator.

Feature: smart-dump-monitoring
"""

import os
import tempfile

import pytest
from hypothesis import given, settings, HealthCheck
from hypothesis import strategies as st
from PIL import Image


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _count_images(root: str, split: str, cls: str) -> int:
    path = os.path.join(root, split, cls)
    if not os.path.isdir(path):
        return 0
    return len([f for f in os.listdir(path) if f.endswith(".jpg")])


# ---------------------------------------------------------------------------
# Property 1: Generated images meet minimum resolution
# Validates: Requirements 1.5
# ---------------------------------------------------------------------------

@settings(max_examples=20, deadline=None, suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture])
@given(num_images_per_class=st.integers(min_value=1, max_value=10))
def test_p1_image_resolution(tmp_path, num_images_per_class):
    # Feature: smart-dump-monitoring, Property 1: Generated images meet minimum resolution
    from odp.data.dataset_generator import generate_dataset

    with tempfile.TemporaryDirectory() as run_dir:
        generate_dataset(
            output_dir=run_dir,
            num_images_per_class=num_images_per_class,
            split_ratio=(0.7, 0.15, 0.15),
            image_size=(224, 224),
        )

        for split in ("train", "val", "test"):
            for cls in ("empty", "filled"):
                folder = os.path.join(run_dir, split, cls)
                if not os.path.isdir(folder):
                    continue
                for fname in os.listdir(folder):
                    if fname.endswith(".jpg"):
                        img = Image.open(os.path.join(folder, fname))
                        w, h = img.size
                        img.close()
                        assert w >= 224, f"Width {w} < 224 for {fname}"
                        assert h >= 224, f"Height {h} < 224 for {fname}"


# ---------------------------------------------------------------------------
# Property 2: Dataset split ratio is respected
# Validates: Requirements 1.6
# ---------------------------------------------------------------------------

@settings(max_examples=20, deadline=None, suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture])
@given(num_images_per_class=st.integers(min_value=5, max_value=20))
def test_p2_split_ratio(tmp_path, num_images_per_class):
    # Feature: smart-dump-monitoring, Property 2: Dataset split ratio is respected
    import math
    from odp.data.dataset_generator import generate_dataset

    split_ratio = (0.7, 0.15, 0.15)

    with tempfile.TemporaryDirectory() as run_dir:
        generate_dataset(
            output_dir=run_dir,
            num_images_per_class=num_images_per_class,
            split_ratio=split_ratio,
            image_size=(224, 224),
        )

        train_frac, val_frac, _ = split_ratio
        expected_train = math.floor(num_images_per_class * train_frac)
        expected_val = math.floor(num_images_per_class * val_frac)
        expected_test = num_images_per_class - expected_train - expected_val

        tolerance = 2  # ±2 images per class

        for cls in ("empty", "filled"):
            actual_train = _count_images(run_dir, "train", cls)
            actual_val = _count_images(run_dir, "val", cls)
            actual_test = _count_images(run_dir, "test", cls)

            assert abs(actual_train - expected_train) <= tolerance, (
                f"train/{cls}: expected ~{expected_train}, got {actual_train}"
            )
            assert abs(actual_val - expected_val) <= tolerance, (
                f"val/{cls}: expected ~{expected_val}, got {actual_val}"
            )
            assert abs(actual_test - expected_test) <= tolerance, (
                f"test/{cls}: expected ~{expected_test}, got {actual_test}"
            )
            # Total must equal num_images_per_class
            assert actual_train + actual_val + actual_test == num_images_per_class, (
                f"{cls}: total images mismatch"
            )
