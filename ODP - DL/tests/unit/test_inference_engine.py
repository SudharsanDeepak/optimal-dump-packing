"""
Unit tests for the InferenceEngine.
Requirements: 5.1, 5.2, 5.3, 5.4
"""

import os
import tempfile

import torch
import pytest
from PIL import Image

from odp.inference.engine import InferenceEngine
from odp.models import InferenceResult, ModelNotFoundError
from odp.training.trainer import _build_model


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_checkpoint(tmpdir: str, filename: str = "model.pt") -> str:
    """Save a fresh (untrained) MobileNetV2 state dict and return the path."""
    model = _build_model("mobilenetv2")
    path = os.path.join(tmpdir, filename)
    torch.save(model.state_dict(), path)
    return path


def _make_image(tmpdir: str, width: int = 224, height: int = 224) -> str:
    """Create a simple RGB JPEG and return its path."""
    img = Image.new("RGB", (width, height), color=(128, 64, 32))
    path = os.path.join(tmpdir, "test_image.jpg")
    img.save(path, "JPEG")
    return path


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_model_loads_from_checkpoint():
    """InferenceEngine should load without error when checkpoint exists."""
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt = _make_checkpoint(tmpdir)
        engine = InferenceEngine(ckpt)
    # No exception means success
    assert engine is not None


def test_predict_return_schema():
    """predict() must return an InferenceResult with label, confidence, needs_recapture."""
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt = _make_checkpoint(tmpdir)
        engine = InferenceEngine(ckpt, confidence_threshold=0.80)
        img_path = _make_image(tmpdir)
        result = engine.predict(img_path)

    assert isinstance(result, InferenceResult), (
        f"Expected InferenceResult, got {type(result)}"
    )
    assert result.label in {"EMPTY", "FILLED"}, (
        f"label must be EMPTY or FILLED, got {result.label!r}"
    )
    assert 0.0 <= result.confidence <= 1.0, (
        f"confidence {result.confidence} not in [0, 1]"
    )
    assert isinstance(result.needs_recapture, bool), (
        "needs_recapture must be a bool"
    )


def test_model_not_found_raises():
    """ModelNotFoundError must be raised when the checkpoint path does not exist."""
    with pytest.raises(ModelNotFoundError):
        InferenceEngine("/nonexistent/path/model.pt")


def test_file_not_found_raises():
    """FileNotFoundError must be raised when the image path does not exist."""
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt = _make_checkpoint(tmpdir)
        engine = InferenceEngine(ckpt)
        with pytest.raises(FileNotFoundError):
            engine.predict("/nonexistent/image.jpg")


def test_needs_recapture_when_low_confidence():
    """needs_recapture must be True when confidence < threshold."""
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt = _make_checkpoint(tmpdir)
        # Set threshold to 1.0 so any real confidence triggers recapture
        engine = InferenceEngine(ckpt, confidence_threshold=1.0)
        img_path = _make_image(tmpdir)
        result = engine.predict(img_path)

    assert result.needs_recapture is True, (
        "needs_recapture should be True when threshold=1.0"
    )


def test_needs_recapture_false_when_high_confidence():
    """needs_recapture must be False when confidence >= threshold."""
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt = _make_checkpoint(tmpdir)
        # Set threshold to 0.0 so any confidence satisfies it
        engine = InferenceEngine(ckpt, confidence_threshold=0.0)
        img_path = _make_image(tmpdir)
        result = engine.predict(img_path)

    assert result.needs_recapture is False, (
        "needs_recapture should be False when threshold=0.0"
    )
