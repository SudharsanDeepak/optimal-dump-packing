"""
Unit tests for the Trainer module.
Requirements: 2.1, 2.2, 2.4, 3.3
"""

import os
import tempfile

import pytest
from PIL import Image

from odp.training.trainer import train
from odp.models import TrainResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_tiny_dataset(base_dir: str, n_per_class: int = 2) -> None:
    """Create a minimal dataset with n_per_class JPEG images per class in train/ and val/."""
    for split in ("train", "val"):
        for cls in ("empty", "filled"):
            cls_dir = os.path.join(base_dir, split, cls)
            os.makedirs(cls_dir, exist_ok=True)
            for i in range(n_per_class):
                img = Image.new("RGB", (224, 224), color=(i * 40, i * 60, i * 80))
                img.save(os.path.join(cls_dir, f"img_{i}.jpg"), "JPEG")


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_mobilenetv2_architecture():
    """
    Train with model_name='mobilenetv2' and verify best_val_accuracy is a float in [0, 1].
    Requirements: 2.1, 2.2
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        make_tiny_dataset(tmpdir)
        ckpt = os.path.join(tmpdir, "checkpoints", "best.pt")
        result = train(
            dataset_dir=tmpdir,
            model_name="mobilenetv2",
            epochs=2,
            patience=5,
            checkpoint_path=ckpt,
            pretrained=False,
        )

    assert isinstance(result.best_val_accuracy, float), (
        "best_val_accuracy should be a float"
    )
    assert 0.0 <= result.best_val_accuracy <= 1.0, (
        f"best_val_accuracy={result.best_val_accuracy} is not in [0, 1]"
    )


def test_efficientnet_architecture():
    """
    Train with model_name='efficientnet_lite' and verify result is a TrainResult.
    Requirements: 2.1
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        make_tiny_dataset(tmpdir)
        ckpt = os.path.join(tmpdir, "checkpoints", "best.pt")
        result = train(
            dataset_dir=tmpdir,
            model_name="efficientnet_lite",
            epochs=2,
            patience=5,
            checkpoint_path=ckpt,
            pretrained=False,
        )

    assert isinstance(result, TrainResult), (
        "train() should return a TrainResult instance"
    )


def test_epoch_count_respected():
    """
    Train with epochs=2 and verify len(result.train_loss_history) <= 2.
    Requirements: 3.3
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        make_tiny_dataset(tmpdir)
        ckpt = os.path.join(tmpdir, "checkpoints", "best.pt")
        result = train(
            dataset_dir=tmpdir,
            model_name="mobilenetv2",
            epochs=2,
            patience=5,
            checkpoint_path=ckpt,
            pretrained=False,
        )

    assert len(result.train_loss_history) <= 2, (
        f"Expected at most 2 epochs, got {len(result.train_loss_history)}"
    )


def test_dataset_loading():
    """
    Verify training completes without error when dataset dir has correct structure.
    Requirements: 3.1, 3.3
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        make_tiny_dataset(tmpdir)
        ckpt = os.path.join(tmpdir, "checkpoints", "best.pt")
        # Should not raise
        result = train(
            dataset_dir=tmpdir,
            model_name="mobilenetv2",
            epochs=1,
            patience=5,
            checkpoint_path=ckpt,
            pretrained=False,
        )

    assert isinstance(result, TrainResult)
    assert len(result.train_loss_history) == 1
    assert len(result.val_loss_history) == 1
    assert len(result.val_accuracy_history) == 1
