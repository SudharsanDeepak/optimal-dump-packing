"""
Trainer module for the Smart Dump Monitoring DL pipeline.
Trains MobileNetV2 or EfficientNet-Lite (b0) on the empty/filled dataset.
"""

import os
import logging

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from odp.models import TrainResult

logger = logging.getLogger(__name__)


def _build_model(model_name: str, pretrained: bool = True) -> nn.Module:
    """Build and return a model with 2-class output head.

    When pretrained=True, loads ImageNet weights and freezes the backbone so
    only the classifier head is trained — much better for small datasets.
    """
    if model_name == "mobilenetv2":
        weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        try:
            model = models.mobilenet_v2(weights=weights)
        except TypeError:
            model = models.mobilenet_v2(pretrained=pretrained)
        if pretrained:
            for param in model.features.parameters():
                param.requires_grad = False
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, 2)
    elif model_name in ("efficientnet_lite", "efficientnet_b0"):
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        try:
            model = models.efficientnet_b0(weights=weights)
        except TypeError:
            model = models.efficientnet_b0(pretrained=pretrained)
        if pretrained:
            for param in model.features.parameters():
                param.requires_grad = False
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, 2)
    else:
        raise ValueError(f"Unsupported model_name: {model_name!r}. Use 'mobilenetv2' or 'efficientnet_lite'.")
    return model


def _get_transforms() -> transforms.Compose:
    """Inference transforms: resize to 224x224, normalize with ImageNet stats."""
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def _get_train_transforms() -> transforms.Compose:
    """Training transforms: augmentation + ImageNet normalization."""
    return transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def train(
    dataset_dir: str,
    model_name: str = "mobilenetv2",
    epochs: int = 15,
    patience: int = 3,
    checkpoint_path: str = "checkpoints/best_model.pt",
    pretrained: bool = True,
) -> TrainResult:
    """
    Train a binary image classifier on the empty/filled dataset.

    Args:
        dataset_dir: Root directory containing train/ and val/ subdirs with empty/ and filled/ classes.
        model_name: Backbone architecture — "mobilenetv2" or "efficientnet_lite".
        epochs: Maximum number of training epochs.
        patience: Early stopping patience (epochs without val loss improvement).
        checkpoint_path: Path to save the best model checkpoint.
        pretrained: If True, load ImageNet weights and freeze backbone (recommended for small datasets).

    Returns:
        TrainResult with per-epoch history and best validation accuracy.
    """
    train_dir = os.path.join(dataset_dir, "train")
    val_dir = os.path.join(dataset_dir, "val")

    if not os.path.isdir(train_dir) or not os.path.isdir(val_dir):
        from odp.models import DatasetNotFoundError
        raise DatasetNotFoundError(
            f"Expected train/ and val/ subdirectories under: {dataset_dir}"
        )

    transform = _get_transforms()
    train_transform = _get_train_transforms()

    train_dataset = datasets.ImageFolder(root=train_dir, transform=train_transform)
    val_dataset = datasets.ImageFolder(root=val_dir, transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _build_model(model_name, pretrained=pretrained).to(device)

    criterion = nn.CrossEntropyLoss()
    # Only optimise the classifier head when backbone is frozen
    trainable = filter(lambda p: p.requires_grad, model.parameters())
    optimizer = torch.optim.Adam(trainable, lr=1e-4)

    # Ensure checkpoint directory exists
    ckpt_dir = os.path.dirname(checkpoint_path)
    if ckpt_dir:
        os.makedirs(ckpt_dir, exist_ok=True)

    train_loss_history: list[float] = []
    val_loss_history: list[float] = []
    val_accuracy_history: list[float] = []

    best_val_accuracy = 0.0
    best_val_loss = float("inf")
    patience_counter = 0

    for epoch in range(epochs):
        # --- Training phase ---
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)

        train_loss = running_loss / max(len(train_dataset), 1)

        # --- Validation phase ---
        model.eval()
        val_running_loss = 0.0
        all_preds: list[int] = []
        all_labels: list[int] = []

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_running_loss += loss.item() * images.size(0)
                preds = outputs.argmax(dim=1)
                all_preds.extend(preds.cpu().tolist())
                all_labels.extend(labels.cpu().tolist())

        val_loss = val_running_loss / max(len(val_dataset), 1)

        # Compute metrics
        acc = accuracy_score(all_labels, all_preds)
        prec = precision_score(all_labels, all_preds, average="binary", zero_division=0)
        rec = recall_score(all_labels, all_preds, average="binary", zero_division=0)
        f1 = f1_score(all_labels, all_preds, average="binary", zero_division=0)

        train_loss_history.append(train_loss)
        val_loss_history.append(val_loss)
        val_accuracy_history.append(acc)

        logger.info(
            "Epoch %d/%d — train_loss=%.4f  val_loss=%.4f  val_acc=%.4f  "
            "precision=%.4f  recall=%.4f  f1=%.4f",
            epoch + 1, epochs, train_loss, val_loss, acc, prec, rec, f1,
        )
        print(
            f"Epoch {epoch + 1}/{epochs} — train_loss={train_loss:.4f}  "
            f"val_loss={val_loss:.4f}  val_acc={acc:.4f}  "
            f"precision={prec:.4f}  recall={rec:.4f}  f1={f1:.4f}"
        )

        # Save checkpoint on best validation accuracy
        if acc > best_val_accuracy:
            best_val_accuracy = acc
            try:
                torch.save(model.state_dict(), checkpoint_path)
                logger.info("Checkpoint saved to %s (val_acc=%.4f)", checkpoint_path, acc)
            except Exception as exc:
                logger.error("Failed to save checkpoint: %s", exc)

        # Early stopping based on validation loss
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                logger.info(
                    "Early stopping triggered at epoch %d (patience=%d)", epoch + 1, patience
                )
                print(f"Early stopping at epoch {epoch + 1} (patience={patience})")
                break

    return TrainResult(
        best_val_accuracy=best_val_accuracy,
        train_loss_history=train_loss_history,
        val_loss_history=val_loss_history,
        val_accuracy_history=val_accuracy_history,
        checkpoint_path=checkpoint_path,
    )
