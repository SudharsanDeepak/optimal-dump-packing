"""
Unit tests for the Deployment Exporter module.
Requirements: 15.1, 15.2, 16.1, 16.2
"""

import os
import tempfile

import torch
import onnxruntime as ort
from PIL import Image

from odp.training.trainer import _build_model
from odp.deployment.exporter import export_onnx, export_tflite, validate_export


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _save_tiny_checkpoint(model, path: str) -> None:
    """Save model state_dict to path."""
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
    torch.save(model.state_dict(), path)


def _make_reference_images(directory: str, count: int = 3) -> list[str]:
    """Create synthetic RGB JPEG images in directory."""
    os.makedirs(directory, exist_ok=True)
    paths = []
    for i in range(count):
        img = Image.new("RGB", (224, 224), color=(i * 30, i * 50, i * 70))
        p = os.path.join(directory, f"ref_{i}.jpg")
        img.save(p, "JPEG")
        paths.append(p)
    return paths


def _build_and_save_model(tmpdir: str) -> str:
    """Build a MobileNetV2 model, save checkpoint, return path."""
    model = _build_model("mobilenetv2")
    model.eval()
    ckpt_path = os.path.join(tmpdir, "model.pt")
    _save_tiny_checkpoint(model, ckpt_path)
    return ckpt_path


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_onnx_file_created():
    """
    export_onnx should create a .onnx file at the specified output_path.
    Requirements: 15.1
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = _build_and_save_model(tmpdir)
        onnx_path = os.path.join(tmpdir, "model.onnx")

        export_onnx(ckpt_path, onnx_path)

        assert os.path.isfile(onnx_path), (
            f"Expected ONNX file at {onnx_path} but it was not created."
        )
        assert os.path.getsize(onnx_path) > 0, "ONNX file should not be empty."


def test_onnx_file_loadable():
    """
    The .onnx file created by export_onnx should be loadable by onnxruntime.InferenceSession.
    Requirements: 15.1
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = _build_and_save_model(tmpdir)
        onnx_path = os.path.join(tmpdir, "model.onnx")

        export_onnx(ckpt_path, onnx_path)

        # Should not raise
        session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        inputs = session.get_inputs()
        assert len(inputs) == 1, "ONNX model should have exactly 1 input."
        assert inputs[0].name == "input", f"Expected input name 'input', got '{inputs[0].name}'."


def test_tflite_file_created():
    """
    export_tflite should create a file at the specified output_path
    (either a real TFLite model or the ONNX fallback).
    Requirements: 15.1
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = _build_and_save_model(tmpdir)
        tflite_path = os.path.join(tmpdir, "model.tflite")

        export_tflite(ckpt_path, tflite_path)

        assert os.path.isfile(tflite_path), (
            f"Expected TFLite file at {tflite_path} but it was not created."
        )
        assert os.path.getsize(tflite_path) > 0, "TFLite file should not be empty."


def test_validate_export_returns_true_for_same_model():
    """
    validate_export should return True when comparing a model to its own ONNX export,
    since both should produce identical predictions.
    Requirements: 15.2, 16.1, 16.2
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = _build_and_save_model(tmpdir)
        onnx_path = os.path.join(tmpdir, "model.onnx")
        img_dir = os.path.join(tmpdir, "images")

        export_onnx(ckpt_path, onnx_path)
        ref_images = _make_reference_images(img_dir)

        result = validate_export(ckpt_path, onnx_path, ref_images)

        assert result is True, (
            "validate_export should return True when comparing a model to its own ONNX export."
        )
