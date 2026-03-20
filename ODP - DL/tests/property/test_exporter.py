"""
Property-based tests for the Deployment Exporter module.
Feature: smart-dump-monitoring
"""

import os
import tempfile

import torch
from PIL import Image
from hypothesis import given, settings, HealthCheck
import hypothesis.strategies as st

from odp.training.trainer import _build_model
from odp.deployment.exporter import export_onnx, validate_export


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _save_tiny_checkpoint(model, path: str) -> None:
    """Save model state_dict to path."""
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
    torch.save(model.state_dict(), path)


def _make_reference_images(directory: str, count: int, width: int, height: int) -> list[str]:
    """Create `count` synthetic RGB JPEG images of given size in directory."""
    os.makedirs(directory, exist_ok=True)
    paths = []
    for i in range(count):
        img = Image.new("RGB", (width, height), color=(i * 20 % 256, i * 40 % 256, i * 60 % 256))
        p = os.path.join(directory, f"ref_{i}.jpg")
        img.save(p, "JPEG")
        paths.append(p)
    return paths


# ---------------------------------------------------------------------------
# Property 23: Exported model produces identical predictions (round-trip)
# Validates: Requirements 15.2, 16.1, 16.2
# ---------------------------------------------------------------------------

# Feature: smart-dump-monitoring, Property 23: Exported model produces identical predictions (round-trip)
@given(
    width=st.integers(min_value=50, max_value=200),
    height=st.integers(min_value=50, max_value=200),
)
@settings(max_examples=10, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_p23_export_round_trip(width, height):
    """
    For any trained model checkpoint and any input image, exporting to ONNX and running
    inference on the exported model should produce the same class label as the original model.

    Validates: Requirements 15.2, 16.1, 16.2
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        # Build a tiny untrained model (weights are random but consistent)
        model = _build_model("mobilenetv2")
        model.eval()

        ckpt_path = os.path.join(tmpdir, "model.pt")
        onnx_path = os.path.join(tmpdir, "model.onnx")
        img_dir = os.path.join(tmpdir, "images")

        _save_tiny_checkpoint(model, ckpt_path)
        export_onnx(ckpt_path, onnx_path)

        ref_images = _make_reference_images(img_dir, count=3, width=width, height=height)

        result = validate_export(ckpt_path, onnx_path, ref_images)

    assert result is True, (
        f"validate_export returned False for images of size {width}x{height}: "
        "PyTorch and ONNX predictions should match for the same model."
    )
