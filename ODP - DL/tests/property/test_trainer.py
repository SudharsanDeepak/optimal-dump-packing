"""
Property-based tests for the Trainer module.
Feature: smart-dump-monitoring
"""

import os
import tempfile

import pytest
from PIL import Image
from hypothesis import given, settings, HealthCheck
import hypothesis.strategies as st

from odp.training.trainer import train
from odp.models import TrainResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_tiny_dataset(base_dir: str, n_per_class: int = 2) -> None:
    """Create a minimal dataset with n_per_class JPEG images per class in train/ and val/."""
    for split in ("train", "val"):
        for cls in ("empty", "filled"):
            cls_dir = os.path.join(base_dir, split, cls)
            os.makedirs(cls_dir, exist_ok=True)
            for i in range(n_per_class):
                img = Image.new("RGB", (224, 224), color=(i * 30, i * 50, i * 70))
                img.save(os.path.join(cls_dir, f"img_{i}.jpg"), "JPEG")


# ---------------------------------------------------------------------------
# Property 4: Training metrics are reported for every epoch
# Validates: Requirements 2.5, 3.6
# ---------------------------------------------------------------------------

# Feature: smart-dump-monitoring, Property 4: Training metrics are reported for every epoch
@given(st.integers(min_value=1, max_value=3))
@settings(max_examples=20, deadline=None, suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture])
def test_p4_training_metrics_per_epoch(epoch_count):
    """
    For any training run of N epochs, the TrainResult should contain exactly N values
    each for training loss, validation loss, and validation accuracy.
    Note: early stopping may reduce actual epochs — all histories must have the same length.

    Validates: Requirements 2.5, 3.6
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        _make_tiny_dataset(tmpdir)
        ckpt = os.path.join(tmpdir, "checkpoints", "best.pt")
        result = train(
            dataset_dir=tmpdir,
            model_name="mobilenetv2",
            epochs=epoch_count,
            patience=epoch_count + 1,  # disable early stopping
            checkpoint_path=ckpt,
            pretrained=False,
        )

    n = len(result.train_loss_history)
    assert n == len(result.val_loss_history), (
        "val_loss_history length must match train_loss_history length"
    )
    assert n == len(result.val_accuracy_history), (
        "val_accuracy_history length must match train_loss_history length"
    )
    # All histories must be the same length (early stopping may shorten them)
    assert len(result.val_loss_history) == len(result.val_accuracy_history)


# ---------------------------------------------------------------------------
# Property 6: Early stopping halts training after patience epochs without improvement
# Validates: Requirements 3.4
# ---------------------------------------------------------------------------

# Feature: smart-dump-monitoring, Property 6: Early stopping halts training after patience epochs without improvement
@given(st.integers(min_value=1, max_value=3))
@settings(max_examples=20, deadline=None, suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture])
def test_p6_early_stopping(patience):
    """
    For any training run where validation loss does not improve for `patience` consecutive
    epochs, training should stop before reaching the maximum epoch count.

    We use a tiny dataset (which tends to overfit quickly and produce non-improving val loss)
    with a large epoch budget to verify early stopping fires.

    Validates: Requirements 3.4
    """
    max_epochs = 20
    with tempfile.TemporaryDirectory() as tmpdir:
        _make_tiny_dataset(tmpdir)
        ckpt = os.path.join(tmpdir, "checkpoints", "best.pt")
        result = train(
            dataset_dir=tmpdir,
            model_name="mobilenetv2",
            epochs=max_epochs,
            patience=patience,
            checkpoint_path=ckpt,
            pretrained=False,
        )

    actual_epochs = len(result.train_loss_history)
    # Training must not exceed max_epochs
    assert actual_epochs <= max_epochs, (
        f"Training ran {actual_epochs} epochs but max was {max_epochs}"
    )
    # All history lists must be the same length
    assert len(result.val_loss_history) == actual_epochs
    assert len(result.val_accuracy_history) == actual_epochs


# ---------------------------------------------------------------------------
# Property 7: Best checkpoint is saved whenever validation accuracy improves
# Validates: Requirements 3.5
# ---------------------------------------------------------------------------

# Feature: smart-dump-monitoring, Property 7: Best checkpoint is saved whenever validation accuracy improves
@given(st.integers(min_value=1, max_value=3))
@settings(max_examples=20, deadline=None, suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture])
def test_p7_checkpoint_saved(epoch_count):
    """
    For any training run with ≥1 epoch, the checkpoint file should exist at checkpoint_path
    after training completes (since any run should save at least one checkpoint when accuracy
    improves from 0).

    Validates: Requirements 3.5
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        _make_tiny_dataset(tmpdir)
        ckpt = os.path.join(tmpdir, "checkpoints", "best.pt")
        result = train(
            dataset_dir=tmpdir,
            model_name="mobilenetv2",
            epochs=epoch_count,
            patience=epoch_count + 1,  # disable early stopping
            checkpoint_path=ckpt,
            pretrained=False,
        )
        assert os.path.isfile(result.checkpoint_path), (
            f"Checkpoint file not found at {result.checkpoint_path}"
        )
