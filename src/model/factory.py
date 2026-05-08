"""Model factory for the deepfake detection system."""

from __future__ import annotations

import timm
import torch.nn as nn

from src.config import settings

SUPPORTED_ARCHS = {"vit_base_patch16_224", "efficientnetv2_s", "efficientnet_b3.ra2_in1k", "efficientnet_b4.ra2_in1k"}


def create_model(arch: str | None = None) -> nn.Module:
    if arch is None:
        arch = settings.model_arch

    # Map legacy name to available pretrained variant
    _ALIAS = {
        "efficientnetv2_s": "efficientnet_b3.ra2_in1k",
    }
    resolved = _ALIAS.get(arch, arch)

    if resolved not in SUPPORTED_ARCHS and arch not in SUPPORTED_ARCHS:
        raise ValueError(
            f"Unsupported architecture: '{arch}'. "
            f"Must be one of: {sorted(SUPPORTED_ARCHS)}"
        )

    model: nn.Module = timm.create_model(resolved, pretrained=True, num_classes=2)
    return model
