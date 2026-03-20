"""
Property-based tests for the Inference Engine.
Feature: smart-dump-monitoring
"""

import os
import tempfile

import torch
import torch.nn as nn
from PIL import Image
from hypothesis import given, settings, HealthCheck
import hypothesis.strategies as st

from odp.inference.engine import InferenceEngine
from odp.training.trainer import _build_model, _get_transforms


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_tiny_checkpoint(tmpdir: str) -> str:
    """Build a tiny MobileNetV2 checkpoint and save it; return the path."""
    model = _build_model("mobilenetv2")
    ckpt_path = os.path.join(tmpdir, "tiny_model.pt")
    torch.save(model.state_dict(), ckpt_path)
    return ckpt_path


def _make_rgb_image(tmpdir: str, width: int, height: int, idx: int = 0) -> str:
    """Create a random-coloured RGB JPEG and return its path."""
    img = Image.new("RGB", (width, height), color=((idx * 37) % 256, (idx * 71) % 256, (idx * 113) % 256))
    path = os.path.join(tmpdir, f"img_{idx}_{width}x{height}.jpg")
    img.save(path, "JPEG")
    return path


# ---------------------------------------------------------------------------
# Property 3: Model output is always a valid binary class
# Validates: Requirements 2.3, 5.1
# ---------------------------------------------------------------------------

# Feature: smart-dump-monitoring, Property 3: Model output is always a valid binary class
@given(
    width=st.integers(min_value=50, max_value=500),
    height=st.integers(min_value=50, max_value=500),
)
@settings(max_examples=20, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_p3_binary_class_output(width, height):
    """
    For any RGB image of any size, the InferenceEngine must return a label in
    {"EMPTY", "FILLED"} and a confidence in [0.0, 1.0].

    Validates: Requirements 2.3, 5.1
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = _make_tiny_checkpoint(tmpdir)
        engine = InferenceEngine(ckpt_path, confidence_threshold=0.80)
        img_path = _make_rgb_image(tmpdir, width, height)
        result = engine.predict(img_path)

    assert result.label in {"EMPTY", "FILLED"}, (
        f"label must be EMPTY or FILLED, got {result.label!r}"
    )
    assert 0.0 <= result.confidence <= 1.0, (
        f"confidence must be in [0, 1], got {result.confidence}"
    )


# ---------------------------------------------------------------------------
# Property 5: Image preprocessing produces normalized 224×224 tensors
# Validates: Requirements 3.2
# ---------------------------------------------------------------------------

# Feature: smart-dump-monitoring, Property 5: Image preprocessing produces normalized 224×224 tensors
@given(
    width=st.integers(min_value=50, max_value=500),
    height=st.integers(min_value=50, max_value=500),
)
@settings(max_examples=20, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_p5_preprocessing_normalization(width, height):
    """
    For any RGB image of any size, the preprocessing pipeline must produce a
    tensor of shape (3, 224, 224) with values normalized using ImageNet stats
    (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]).
    The normalized range is approximately [-2.64, 2.64].

    Validates: Requirements 3.2
    """
    transforms = _get_transforms()
    img = Image.new("RGB", (width, height), color=(100, 150, 200))
    tensor = transforms(img)

    assert tensor.shape == (3, 224, 224), (
        f"Expected tensor shape (3, 224, 224), got {tuple(tensor.shape)}"
    )
    # ImageNet-normalized values are in roughly [-2.64, 2.64]
    assert float(tensor.min()) >= -3.0, (
        f"Tensor min value {tensor.min().item()} is unexpectedly low"
    )
    assert float(tensor.max()) <= 3.0, (
        f"Tensor max value {tensor.max().item()} is unexpectedly high"
    )


# ---------------------------------------------------------------------------
# Property 8: Low-confidence inference triggers recapture signal
# Validates: Requirements 5.2
# ---------------------------------------------------------------------------

# Feature: smart-dump-monitoring, Property 8: Low-confidence inference triggers recapture signal
@given(
    confidence_threshold=st.floats(min_value=0.0, max_value=0.999),
)
@settings(max_examples=20, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_p8_low_confidence_recapture(confidence_threshold):
    """
    When the model returns equal logits for both classes (softmax → 0.5 each),
    and the confidence_threshold is set above 0.5, needs_recapture must be True.

    Validates: Requirements 5.2
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = _make_tiny_checkpoint(tmpdir)
        # Use a threshold that is always above 0.5 to guarantee recapture
        engine = InferenceEngine(ckpt_path, confidence_threshold=0.999)

        # Monkeypatch the model to always return equal logits → softmax = [0.5, 0.5]
        class _FixedModel(nn.Module):
            def forward(self, x):
                batch = x.shape[0]
                return torch.zeros(batch, 2)  # equal logits → softmax 0.5 each

        engine._model = _FixedModel()

        img_path = _make_rgb_image(tmpdir, 100, 100)
        result = engine.predict(img_path)

    # softmax([0, 0]) = [0.5, 0.5], max confidence = 0.5 < 0.999 threshold
    assert result.needs_recapture is True, (
        f"Expected needs_recapture=True when confidence=0.5 < threshold=0.999, "
        f"got needs_recapture={result.needs_recapture}"
    )
    assert 0.0 <= result.confidence <= 1.0
    assert result.label in {"EMPTY", "FILLED"}
