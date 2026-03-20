"""
Evaluator module for the Smart Dump Monitoring DL pipeline.
Evaluates a trained MobileNetV2 checkpoint on a test dataset.
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torchvision import datasets

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from odp.models import DatasetNotFoundError, EvalResult, ModelNotFoundError
from odp.training.trainer import _build_model, _get_transforms


def evaluate(model_path: str, test_dir: str, output_dir: str) -> EvalResult:
    """
    Evaluate a trained checkpoint on the test dataset.

    Args:
        model_path: Path to the .pt checkpoint file.
        test_dir:   Root directory containing empty/ and filled/ subdirs.
        output_dir: Directory where output files are saved.

    Returns:
        EvalResult with accuracy, precision, recall, f1, confusion_matrix, report_path.

    Raises:
        ModelNotFoundError: If checkpoint file does not exist.
        DatasetNotFoundError: If test_dir does not exist.
    """
    if not os.path.isfile(model_path):
        raise ModelNotFoundError(f"Checkpoint not found: {model_path}")

    if not os.path.isdir(test_dir):
        raise DatasetNotFoundError(f"Test directory not found: {test_dir}")

    os.makedirs(output_dir, exist_ok=True)

    # --- Load model ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _build_model("mobilenetv2").to(device)
    state = torch.load(model_path, map_location=device)
    model.load_state_dict(state)
    model.eval()

    # --- Load dataset ---
    transform = _get_transforms()
    dataset = datasets.ImageFolder(root=test_dir, transform=transform)
    loader = torch.utils.data.DataLoader(dataset, batch_size=8, shuffle=False, num_workers=0)

    all_preds: list[int] = []
    all_labels: list[int] = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images)
            preds = outputs.argmax(dim=1)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    # --- Metrics ---
    acc = accuracy_score(all_labels, all_preds)
    prec = precision_score(all_labels, all_preds, average="binary", zero_division=0)
    rec = recall_score(all_labels, all_preds, average="binary", zero_division=0)
    f1 = f1_score(all_labels, all_preds, average="binary", zero_division=0)
    cm = confusion_matrix(all_labels, all_preds).tolist()

    class_names = dataset.classes  # e.g. ["empty", "filled"]

    # --- Confusion matrix PNG ---
    cm_path = os.path.join(output_dir, "confusion_matrix.png")
    _save_confusion_matrix(cm, class_names, cm_path)

    # --- Accuracy/loss bar chart PNG ---
    graph_path = os.path.join(output_dir, "accuracy_loss.png")
    _save_accuracy_chart(acc, prec, rec, f1, graph_path)

    # --- Classification report JSON ---
    report_path = os.path.join(output_dir, "classification_report.json")
    report_data = {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "per_class": classification_report(
            all_labels, all_preds, target_names=class_names, output_dict=True, zero_division=0
        ),
    }
    with open(report_path, "w") as fh:
        json.dump(report_data, fh, indent=2)

    return EvalResult(
        accuracy=acc,
        precision=prec,
        recall=rec,
        f1=f1,
        confusion_matrix=cm,
        report_path=report_path,
    )


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _save_confusion_matrix(cm: list[list[int]], class_names: list[str], path: str) -> None:
    cm_arr = np.array(cm)
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm_arr, interpolation="nearest", cmap=plt.cm.Blues)
    fig.colorbar(im, ax=ax)
    ax.set(
        xticks=range(len(class_names)),
        yticks=range(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        xlabel="Predicted",
        ylabel="True",
        title="Confusion Matrix",
    )
    for i in range(cm_arr.shape[0]):
        for j in range(cm_arr.shape[1]):
            ax.text(j, i, str(cm_arr[i, j]), ha="center", va="center", color="black")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _save_accuracy_chart(acc: float, prec: float, rec: float, f1: float, path: str) -> None:
    labels = ["Accuracy", "Precision", "Recall", "F1"]
    values = [acc, prec, rec, f1]
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(labels, values, color=["steelblue", "darkorange", "green", "red"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Evaluation Metrics")
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f"{val:.3f}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
