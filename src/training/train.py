"""Fine-tuning script for deepfake detection on FaceForensics++.

Usage:
    python -m src.training.train \\
        --data-root data/ \\
        --arch efficientnetv2_s \\
        --epochs 20 \\
        --batch-size 32 \\
        --lr 1e-4 \\
        --output-dir checkpoints/

The script:
  1. Loads EfficientNetV2-S (or ViT) with pretrained ImageNet weights.
  2. Freezes the backbone for the first N epochs (head-only warmup).
  3. Unfreezes all layers and fine-tunes end-to-end.
  4. Logs every epoch to MLflow.
  5. Saves the best checkpoint (by val AUC-ROC) to --output-dir.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from src.model.factory import create_model, SUPPORTED_ARCHS
from src.training.dataset import make_loaders
from src.training.evaluate import evaluate

# Optional MLflow — skip gracefully if not configured
try:
    import mlflow
    _MLFLOW = True
except ImportError:
    _MLFLOW = False


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _freeze_backbone(model: nn.Module) -> None:
    """Freeze all parameters except the final classification head."""
    for name, param in model.named_parameters():
        if "head" not in name and "classifier" not in name and "fc" not in name:
            param.requires_grad = False


def _unfreeze_all(model: nn.Module) -> None:
    for param in model.parameters():
        param.requires_grad = True


def _count_trainable(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train(
    data_root: str,
    arch: str = "efficientnetv2_s",
    epochs: int = 20,
    warmup_epochs: int = 3,
    batch_size: int = 32,
    lr: float = 1e-4,
    weight_decay: float = 1e-2,
    output_dir: str = "checkpoints",
    max_per_class: int | None = None,
    num_workers: int = 0,
    mlflow_uri: str = "http://localhost:5000",
) -> Path:
    """Train and return path to best checkpoint."""

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # --- Data ---
    train_loader, val_loader, _ = make_loaders(
        data_root, batch_size=batch_size,
        num_workers=num_workers, max_per_class=max_per_class,
    )

    # --- Model ---
    model = create_model(arch).to(device)
    _freeze_backbone(model)
    print(f"Warmup phase — trainable params: {_count_trainable(model):,}")

    # --- Loss & optimiser ---
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)

    # --- MLflow ---
    if _MLFLOW:
        try:
            mlflow.set_tracking_uri(mlflow_uri)
            mlflow.set_experiment("deepfake-finetuning")
            run = mlflow.start_run()
            mlflow.log_params({"arch": arch, "epochs": epochs, "lr": lr, "batch_size": batch_size})
        except Exception:
            run = None
    else:
        run = None

    # --- Output dir ---
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    best_path = out / f"{arch}_best.pth"
    best_auc = 0.0

    # --- Epoch loop ---
    for epoch in range(1, epochs + 1):

        # Unfreeze backbone after warmup
        if epoch == warmup_epochs + 1:
            _unfreeze_all(model)
            optimizer = AdamW(model.parameters(), lr=lr / 5, weight_decay=weight_decay)
            scheduler = CosineAnnealingLR(optimizer, T_max=epochs - warmup_epochs)
            print(f"Epoch {epoch}: unfreezing backbone — trainable params: {_count_trainable(model):,}")

        # Train
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for batch_idx, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item() * images.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += images.size(0)

            if (batch_idx + 1) % 20 == 0:
                print(f"  Epoch {epoch}/{epochs} | batch {batch_idx+1}/{len(train_loader)} "
                      f"| loss {loss.item():.4f}")

        scheduler.step()
        train_loss = total_loss / total
        train_acc  = correct / total

        # Validate
        val_metrics = evaluate(model, val_loader, device)
        val_auc = val_metrics["auc_roc"]
        val_acc = val_metrics["accuracy"]
        val_f1  = val_metrics["f1"]

        print(f"Epoch {epoch}/{epochs} | train_loss={train_loss:.4f} train_acc={train_acc:.3f} "
              f"| val_auc={val_auc:.4f} val_acc={val_acc:.3f} val_f1={val_f1:.3f}")

        # Log to MLflow
        if run and _MLFLOW:
            try:
                mlflow.log_metrics({
                    "train_loss": train_loss, "train_acc": train_acc,
                    "val_auc_roc": val_auc, "val_accuracy": val_acc, "val_f1": val_f1,
                }, step=epoch)
            except Exception:
                pass

        # Save best
        if val_auc > best_auc:
            best_auc = val_auc
            torch.save(model.state_dict(), best_path)
            print(f"  ✓ New best AUC-ROC: {best_auc:.4f} → saved to {best_path}")

    if run and _MLFLOW:
        try:
            mlflow.log_metric("best_val_auc_roc", best_auc)
            mlflow.end_run()
        except Exception:
            pass

    print(f"\nTraining complete. Best val AUC-ROC: {best_auc:.4f}")
    print(f"Best checkpoint: {best_path}")
    return best_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fine-tune deepfake detector on FaceForensics++")
    p.add_argument("--data-root",      default="data",            help="Root of prepared dataset")
    p.add_argument("--arch",           default="efficientnetv2_s", choices=sorted(SUPPORTED_ARCHS))
    p.add_argument("--epochs",         type=int,   default=20)
    p.add_argument("--warmup-epochs",  type=int,   default=3,     help="Epochs to train head only")
    p.add_argument("--batch-size",     type=int,   default=32)
    p.add_argument("--lr",             type=float, default=1e-4)
    p.add_argument("--weight-decay",   type=float, default=1e-2)
    p.add_argument("--output-dir",     default="checkpoints")
    p.add_argument("--max-per-class",  type=int,   default=None,  help="Cap samples per class (for quick tests)")
    p.add_argument("--num-workers",    type=int,   default=0)
    p.add_argument("--mlflow-uri",     default="http://localhost:5000")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse()
    best = train(
        data_root=args.data_root,
        arch=args.arch,
        epochs=args.epochs,
        warmup_epochs=args.warmup_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        output_dir=args.output_dir,
        max_per_class=args.max_per_class,
        num_workers=args.num_workers,
        mlflow_uri=args.mlflow_uri,
    )
    print(f"\nTo use this checkpoint, add to your .env:\nMODEL_WEIGHTS_PATH={best}")
