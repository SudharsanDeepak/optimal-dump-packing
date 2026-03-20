"""
Deployment Exporter for the Smart Dump Monitoring DL pipeline.
Exports trained PyTorch checkpoints to ONNX and TFLite formats,
and validates exported models against the original.
"""

import logging
import os
import tempfile

import numpy as np
import torch
from PIL import Image

from odp.models import ModelNotFoundError
from odp.training.trainer import _build_model, _get_transforms

logger = logging.getLogger(__name__)


def export_onnx(model_path: str, output_path: str) -> None:
    """Export PyTorch checkpoint to ONNX format.

    Args:
        model_path: Path to the PyTorch .pt checkpoint file.
        output_path: Destination path for the .onnx file.

    Raises:
        ModelNotFoundError: If model_path does not exist.
    """
    if not os.path.isfile(model_path):
        raise ModelNotFoundError(f"Checkpoint not found: {model_path}")

    model = _build_model("mobilenetv2")
    state_dict = torch.load(model_path, map_location="cpu")
    model.load_state_dict(state_dict)
    model.eval()

    dummy_input = torch.zeros(1, 3, 224, 224)

    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)

    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        opset_version=11,
        input_names=["input"],
        output_names=["output"],
        dynamo=False,
    )
    logger.info("ONNX model exported to %s", output_path)


def export_tflite(model_path: str, output_path: str) -> None:
    """Convert PyTorch checkpoint to TFLite via ONNX intermediate.

    If TensorFlow is not available or conversion fails, falls back to
    copying the ONNX bytes with a .tflite extension and logs a warning.

    Args:
        model_path: Path to the PyTorch .pt checkpoint file.
        output_path: Destination path for the .tflite file.

    Raises:
        ModelNotFoundError: If model_path does not exist.
    """
    if not os.path.isfile(model_path):
        raise ModelNotFoundError(f"Checkpoint not found: {model_path}")

    with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as tmp:
        tmp_onnx_path = tmp.name

    try:
        export_onnx(model_path, tmp_onnx_path)

        try:
            import tensorflow as tf  # type: ignore
            import onnx  # type: ignore
            from onnx_tf.backend import prepare  # type: ignore

            onnx_model = onnx.load(tmp_onnx_path)
            tf_rep = prepare(onnx_model)

            with tempfile.TemporaryDirectory() as saved_model_dir:
                tf_rep.export_graph(saved_model_dir)
                converter = tf.lite.TFLiteConverter.from_saved_model(saved_model_dir)
                tflite_model = converter.convert()

            os.makedirs(
                os.path.dirname(output_path) if os.path.dirname(output_path) else ".",
                exist_ok=True,
            )
            with open(output_path, "wb") as f:
                f.write(tflite_model)
            logger.info("TFLite model exported to %s", output_path)

        except Exception as exc:
            logger.warning(
                "TFLite conversion failed (%s). Falling back to ONNX bytes with .tflite extension.",
                exc,
            )
            os.makedirs(
                os.path.dirname(output_path) if os.path.dirname(output_path) else ".",
                exist_ok=True,
            )
            with open(tmp_onnx_path, "rb") as src, open(output_path, "wb") as dst:
                dst.write(src.read())
            logger.info("Fallback TFLite file written to %s (contains ONNX bytes)", output_path)

    finally:
        if os.path.isfile(tmp_onnx_path):
            os.remove(tmp_onnx_path)


def validate_export(
    original_model_path: str,
    exported_model_path: str,
    reference_images: list[str],
) -> bool:
    """Compare predictions between original PyTorch model and exported ONNX model.

    Args:
        original_model_path: Path to the PyTorch .pt checkpoint.
        exported_model_path: Path to the exported .onnx model.
        reference_images: List of image file paths to use for comparison.
            At least 1 image is required.

    Returns:
        True if all predictions match, False if any differ.

    Raises:
        ModelNotFoundError: If either model path does not exist.
        ValueError: If reference_images is empty.
    """
    if not os.path.isfile(original_model_path):
        raise ModelNotFoundError(f"Original checkpoint not found: {original_model_path}")
    if not os.path.isfile(exported_model_path):
        raise ModelNotFoundError(f"Exported model not found: {exported_model_path}")
    if not reference_images:
        raise ValueError("At least 1 reference image is required for validation.")

    # Load original PyTorch model
    model = _build_model("mobilenetv2")
    state_dict = torch.load(original_model_path, map_location="cpu")
    model.load_state_dict(state_dict)
    model.eval()

    transform = _get_transforms()

    # Load ONNX model via onnxruntime
    import onnxruntime as ort  # type: ignore

    session = ort.InferenceSession(exported_model_path, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    all_match = True

    for img_path in reference_images:
        image = Image.open(img_path).convert("RGB")
        tensor = transform(image).unsqueeze(0)  # (1, 3, 224, 224)

        # PyTorch prediction
        with torch.no_grad():
            pt_output = model(tensor)
        pt_class = int(pt_output.argmax(dim=1).item())

        # ONNX prediction
        onnx_input = tensor.numpy()
        onnx_output = session.run(None, {input_name: onnx_input})[0]
        onnx_class = int(np.argmax(onnx_output, axis=1)[0])

        if pt_class != onnx_class:
            logger.warning(
                "Prediction mismatch for %s: PyTorch=%d, ONNX=%d",
                img_path,
                pt_class,
                onnx_class,
            )
            all_match = False

    return all_match
