"""
Inference engine for the Smart Dump Monitoring DL pipeline.
Loads a trained MobileNetV2 checkpoint and classifies dump images as EMPTY or FILLED.
"""

import os
import logging

import torch
from PIL import Image

from odp.models import InferenceResult, ModelNotFoundError
from odp.training.trainer import _build_model, _get_transforms

logger = logging.getLogger(__name__)

# Class index mapping: ImageFolder sorts alphabetically → 0=empty, 1=filled
_CLASS_NAMES = {0: "EMPTY", 1: "FILLED"}

_DEFAULT_CHECKPOINT = os.path.join(
    os.path.dirname(__file__), "..", "..", "checkpoints", "best_model.pt"
)


class InferenceEngine:
    """Loads a trained checkpoint and runs inference on single images."""

    def __init__(self, model_path: str, confidence_threshold: float = 0.80) -> None:
        if not os.path.isfile(model_path):
            raise ModelNotFoundError(
                f"Checkpoint not found: {model_path}"
            )
        self._threshold = confidence_threshold
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model = _build_model("mobilenetv2").to(self._device)
        state_dict = torch.load(model_path, map_location=self._device)
        self._model.load_state_dict(state_dict)
        self._model.eval()
        self._transforms = _get_transforms()
        logger.info("InferenceEngine loaded checkpoint from %s", model_path)

    def predict(self, image_path: str) -> InferenceResult:
        """
        Run inference on a single image.

        Args:
            image_path: Path to the image file.

        Returns:
            InferenceResult with label, confidence, and needs_recapture flag.

        Raises:
            FileNotFoundError: If image_path does not exist.
        """
        if not os.path.isfile(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")

        image = Image.open(image_path).convert("RGB")
        tensor = self._transforms(image).unsqueeze(0).to(self._device)

        with torch.no_grad():
            logits = self._model(tensor)
            probs = torch.softmax(logits, dim=1).squeeze(0)

        class_idx = int(probs.argmax().item())
        confidence = float(probs[class_idx].item())
        label = _CLASS_NAMES[class_idx]
        needs_recapture = confidence < self._threshold

        return InferenceResult(
            label=label,
            confidence=confidence,
            needs_recapture=needs_recapture,
        )


# ---------------------------------------------------------------------------
# Module-level convenience function
# ---------------------------------------------------------------------------

_default_engine: "InferenceEngine | None" = None


def predict_image(image_path: str) -> dict:
    """
    Module-level convenience function using a default InferenceEngine.

    Loads the engine from checkpoints/best_model.pt on first call.

    Returns:
        {"class": "EMPTY"|"FILLED", "confidence": float}

    Raises:
        ModelNotFoundError: If the default checkpoint is missing.
        FileNotFoundError: If image_path does not exist.
    """
    global _default_engine
    if _default_engine is None:
        checkpoint = os.path.normpath(_DEFAULT_CHECKPOINT)
        if not os.path.isfile(checkpoint):
            raise ModelNotFoundError(
                f"Default checkpoint not found: {checkpoint}"
            )
        _default_engine = InferenceEngine(checkpoint)

    result = _default_engine.predict(image_path)
    return {"class": result.label, "confidence": result.confidence}
