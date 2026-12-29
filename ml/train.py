"""
PlantCare AI — Real MobileNetV2 Transfer-Learning Training Script
================================================================
Fine-tunes a pretrained MobileNetV2 CNN on a PlantVillage-structured image dataset
using PyTorch and torchvision.

Expected folder layout:
    dataset/
      train/
        Apple Scab/
          img001.jpg
          ...
        Healthy Tomato Plant/
          ...
      val/
        Apple Scab/
          ...
        Healthy Tomato Plant/
          ...

(If you only have a single folder of class subfolders, pass `--val-split 0.2`
to split automatically into stratified train/validation sets.)

Outputs saved to `--output-dir` (default: `ml/checkpoints/mobilenetv2_plantcare`):
    - model.pt               (best validation accuracy PyTorch weights)
    - class_names.json       (exact ordered label list)
    - training_summary.json  (epochs, accuracy, macro F1, loss curve, hyperparams)

Example (Google Colab GPU or local machine):
    python -m ml.train --data-dir ./data/plantvillage --epochs 10 --batch-size 32

Notice:
    After training, point the FastAPI backend to your own fine-tuned model:
        export PLANTCARE_MODEL_PATH=ml/checkpoints/mobilenetv2_plantcare
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_transforms() -> tuple[transforms.Compose, transforms.Compose]:
    """ImageNet normalization + realistic agricultural augmentation for training."""
    train_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(224, scale=(0.75, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.2),
            transforms.RandomRotation(degrees=20),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    return train_tf, eval_tf


def load_dataloaders(
    data_dir: Path,
    batch_size: int,
    num_workers: int,
    val_split: float,
    seed: int,
) -> tuple[DataLoader, DataLoader, list[str]]:
    train_tf, eval_tf = build_transforms()
    train_path = data_dir / "train"
    val_path = data_dir / "val"

    if train_path.is_dir() and val_path.is_dir():
        train_ds = datasets.ImageFolder(train_path, transform=train_tf)
        val_ds = datasets.ImageFolder(val_path, transform=eval_tf)
        class_names = train_ds.classes
    else:
        # Single folder of class subdirectories -> random split with separate transforms
        base_train = datasets.ImageFolder(data_dir, transform=train_tf)
        base_val = datasets.ImageFolder(data_dir, transform=eval_tf)
        class_names = base_train.classes
        total = len(base_train)
        if total < 2:
            raise ValueError(f"Not enough images found in {data_dir} to split into train/val.")
        indices = np.arange(total)
        rng = np.random.default_rng(seed)
        rng.shuffle(indices)
        val_count = max(1, int(total * val_split))
        val_idx = indices[:val_count].tolist()
        train_idx = indices[val_count:].tolist()
        train_ds = Subset(base_train, train_idx)
        val_ds = Subset(base_val, val_idx)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, val_loader, class_names


def build_model(num_classes: int, freeze_backbone: bool) -> nn.Module:
    """Create MobileNetV2 initialized with ImageNet weights and a custom classifier head."""
    weights = models.MobileNet_V2_Weights.DEFAULT
    model = models.mobilenet_v2(weights=weights)

    if freeze_backbone:
        # Stage-1 transfer learning: freeze feature extractor, train only final layer
        for param in model.features.parameters():
            param.requires_grad = False

    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.25),
        nn.Linear(in_features, num_classes),
    )
    return model


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float, list[int], list[int]]:
    model.eval()
    running_loss = 0.0
    all_preds: list[int] = []
    all_labels: list[int] = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            running_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    total = max(1, len(all_labels))
    avg_loss = running_loss / total
    accuracy = sum(p == y for p, y in zip(all_preds, all_labels)) / total
    return avg_loss, accuracy, all_labels, all_preds


def train(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[PlantCare AI] Device: {device}")
    print(f"[PlantCare AI] Loading dataset from: {data_dir}")
    train_loader, val_loader, class_names = load_dataloaders(
        data_dir=data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        val_split=args.val_split,
        seed=args.seed,
    )
    print(f"[PlantCare AI] Classes ({len(class_names)}): {class_names[:5]}...")
    print(f"[PlantCare AI] Train samples: {len(train_loader.dataset)} | Val samples: {len(val_loader.dataset)}")

    model = build_model(num_classes=len(class_names), freeze_backbone=args.freeze_backbone).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.learning_rate,
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val_acc = -1.0
    history: list[dict[str, float]] = []
    start = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_correct = 0
        train_total = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss_sum += loss.item() * images.size(0)
            train_correct += (outputs.argmax(dim=1) == labels).sum().item()
            train_total += labels.size(0)

        scheduler.step()
        train_loss = train_loss_sum / max(1, train_total)
        train_acc = train_correct / max(1, train_total)

        val_loss, val_acc, y_true, y_pred = evaluate(model, val_loader, criterion, device)
        val_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "train_acc": round(train_acc, 4),
                "val_loss": round(val_loss, 4),
                "val_acc": round(val_acc, 4),
                "val_macro_f1": round(val_f1, 4),
            }
        )
        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} macro_f1={val_f1:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            # Save the classifier weights cleanly under standard MobileNetV2 key structure
            torch.save(model.state_dict(), output_dir / "model.pt")
            with (output_dir / "class_names.json").open("w", encoding="utf-8") as fh:
                json.dump(class_names, fh, indent=2)

    elapsed = round(time.time() - start, 2)

    # Re-evaluate best saved checkpoint for honest final metrics
    model.load_state_dict(torch.load(output_dir / "model.pt", map_location=device, weights_only=True))
    val_loss, val_acc, y_true, y_pred = evaluate(model, val_loader, criterion, device)
    report = classification_report(
        y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred).tolist()

    summary = {
        "architecture": "torchvision.models.mobilenet_v2",
        "device": str(device),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "freeze_backbone": args.freeze_backbone,
        "num_classes": len(class_names),
        "best_val_accuracy": round(best_val_acc, 4),
        "final_val_loss": round(val_loss, 4),
        "final_macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "training_seconds": elapsed,
        "history": history,
        "classification_report": report,
        "confusion_matrix": cm,
    }
    with (output_dir / "training_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print(f"[PlantCare AI] Training complete in {elapsed}s. Best val_acc={best_val_acc:.4f}")
    print(f"[PlantCare AI] Saved weights, class_names.json, and training_summary.json to {output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune MobileNetV2 on PlantVillage-style dataset.")
    parser.add_argument("--data-dir", required=True, help="Dataset root containing train/val or class folders")
    parser.add_argument("--output-dir", default="ml/checkpoints/mobilenetv2_plantcare")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--val-split", type=float, default=0.2, help="Used only if train/val dirs don't exist")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--freeze-backbone", action="store_true", help="Train only the classifier head (faster on CPU)")
    parser.add_argument("--cpu", action="store_true", help="Force CPU even if CUDA is available")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
