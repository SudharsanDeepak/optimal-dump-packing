"""
Unit tests for the Evaluator module.
Requirements: 2.3
"""

import json
import os
import tempfile

import pytest
from PIL import Image

from odp.training.trainer import train
from odp.training.evaluator import evaluate
from odp.models import EvalResult, ModelNotFoundError, DatasetNotFoundError


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_split(base_dir: str, split: str, n_per_class: int = 2) -> None:
    for cls in ("empty", "filled"):
        cls_dir = os.path.join(base_dir, split, cls)
        os.makedirs(cls_dir, exist_ok=True)
        for i in range(n_per_class):
            img = Image.new("RGB", (224, 224), color=(i * 40, i * 60, i * 80))
            img.save(os.path.join(cls_dir, f"img_{i}.jpg"), "JPEG")


# ---------------------------------------------------------------------------
# Fixture: train a tiny model and evaluate it
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def eval_artifacts():
    """
    Train a tiny model (1 epoch, 2 images/class) then evaluate it.
    Returns (result, output_dir_path) so tests can inspect files.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        dataset_dir = os.path.join(tmpdir, "dataset")
        _make_split(dataset_dir, "train", n_per_class=2)
        _make_split(dataset_dir, "val", n_per_class=2)
        _make_split(dataset_dir, "test", n_per_class=2)

        ckpt = os.path.join(tmpdir, "checkpoints", "best.pt")
        train(
            dataset_dir=dataset_dir,
            model_name="mobilenetv2",
            epochs=1,
            patience=5,
            checkpoint_path=ckpt,
        )

        output_dir = os.path.join(tmpdir, "eval_output")
        test_dir = os.path.join(dataset_dir, "test")
        result = evaluate(model_path=ckpt, test_dir=test_dir, output_dir=output_dir)

        # Yield a snapshot of the output files so the tempdir stays alive
        files = {
            "confusion_matrix": os.path.join(output_dir, "confusion_matrix.png"),
            "accuracy_loss": os.path.join(output_dir, "accuracy_loss.png"),
            "report": os.path.join(output_dir, "classification_report.json"),
        }
        # Read report JSON while tmpdir is still alive
        with open(files["report"]) as fh:
            report_data = json.load(fh)

        yield {
            "result": result,
            "confusion_matrix_exists": os.path.isfile(files["confusion_matrix"]),
            "accuracy_loss_exists": os.path.isfile(files["accuracy_loss"]),
            "report_exists": os.path.isfile(files["report"]),
            "report_data": report_data,
        }


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_confusion_matrix_file_exists(eval_artifacts):
    """confusion_matrix.png must be created in output_dir."""
    assert eval_artifacts["confusion_matrix_exists"], (
        "confusion_matrix.png was not created in output_dir"
    )


def test_graph_file_exists(eval_artifacts):
    """accuracy_loss.png must be created in output_dir."""
    assert eval_artifacts["accuracy_loss_exists"], (
        "accuracy_loss.png was not created in output_dir"
    )


def test_report_json_structure(eval_artifacts):
    """classification_report.json must exist and contain accuracy, precision, recall, f1."""
    assert eval_artifacts["report_exists"], (
        "classification_report.json was not created in output_dir"
    )
    data = eval_artifacts["report_data"]
    for key in ("accuracy", "precision", "recall", "f1"):
        assert key in data, f"Missing key '{key}' in classification_report.json"


def test_eval_result_type(eval_artifacts):
    """evaluate() must return an EvalResult instance."""
    assert isinstance(eval_artifacts["result"], EvalResult)


def test_model_not_found_error():
    """evaluate() raises ModelNotFoundError when checkpoint is missing."""
    with tempfile.TemporaryDirectory() as tmpdir:
        _make_split(tmpdir, "", n_per_class=1)
        with pytest.raises(ModelNotFoundError):
            evaluate(
                model_path=os.path.join(tmpdir, "nonexistent.pt"),
                test_dir=tmpdir,
                output_dir=os.path.join(tmpdir, "out"),
            )


def test_dataset_not_found_error():
    """evaluate() raises DatasetNotFoundError when test_dir is missing."""
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create a dummy checkpoint file
        ckpt = os.path.join(tmpdir, "dummy.pt")
        import torch
        torch.save({}, ckpt)
        with pytest.raises(DatasetNotFoundError):
            evaluate(
                model_path=ckpt,
                test_dir=os.path.join(tmpdir, "no_such_dir"),
                output_dir=os.path.join(tmpdir, "out"),
            )
