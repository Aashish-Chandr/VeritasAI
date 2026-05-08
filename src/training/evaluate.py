"""Evaluation utilities — AUC-ROC, accuracy, F1."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score
import numpy as np


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    """Run inference over *loader* and return metrics dict."""
    model.eval()
    all_labels: list[int] = []
    all_probs:  list[float] = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            logits = model(images)
            probs  = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            all_probs.extend(probs.tolist())
            all_labels.extend(labels.numpy().tolist())

    labels_arr = np.array(all_labels)
    probs_arr  = np.array(all_probs)
    preds_arr  = (probs_arr >= 0.5).astype(int)

    auc = float(roc_auc_score(labels_arr, probs_arr)) if len(set(labels_arr)) > 1 else 0.0
    acc = float(accuracy_score(labels_arr, preds_arr))
    f1  = float(f1_score(labels_arr, preds_arr, zero_division=0))

    return {"auc_roc": auc, "accuracy": acc, "f1": f1}
