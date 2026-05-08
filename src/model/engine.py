"""Inference engine for deepfake detection."""

from __future__ import annotations

import tempfile
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import settings
from src.model.factory import create_model
from src.model.media import extract_frames
from src.models import DetectionResult, MediaInput

# ImageNet normalization constants
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_INPUT_SIZE = 224


def _preprocess_frame(bgr_frame: np.ndarray) -> torch.Tensor:
    """Resize, convert BGR→RGB, normalize to ImageNet stats, return CHW tensor."""
    resized = cv2.resize(bgr_frame, (_INPUT_SIZE, _INPUT_SIZE))
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    normalized = (rgb.astype(np.float32) / 255.0 - _IMAGENET_MEAN) / _IMAGENET_STD
    # HWC → CHW
    tensor = torch.from_numpy(normalized.transpose(2, 0, 1))
    return tensor


class DetectionEngine:
    """Runs deepfake detection inference on a :class:`~src.models.MediaInput`."""

    def __init__(
        self,
        model: Optional[nn.Module] = None,
        weights_path: Optional[str] = None,
    ) -> None:
        self._model: nn.Module = model if model is not None else create_model()
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Resolve weights: explicit arg → settings → auto-discover checkpoints/
        resolved_path = weights_path or settings.model_weights_path or None
        if not resolved_path:
            # Auto-discover best checkpoint
            for candidate in [
                Path("checkpoints") / f"{settings.model_arch}_best.pth",
                Path("checkpoints") / "best.pth",
            ]:
                if candidate.exists():
                    resolved_path = str(candidate)
                    print(f"[DetectionEngine] Auto-loaded checkpoint: {resolved_path}")
                    break

        if resolved_path and Path(resolved_path).exists():
            state = torch.load(resolved_path, map_location=self._device, weights_only=True)
            self._model.load_state_dict(state)
            print(f"[DetectionEngine] Weights loaded from {resolved_path}")
        else:
            print("[DetectionEngine] No checkpoint found — using pretrained ImageNet weights only")

        self._model.to(self._device)
        self._model.eval()

    def predict(self, media_input: MediaInput) -> DetectionResult:
        """Run inference on *media_input* and return a :class:`~src.models.DetectionResult`.

        Steps:
        1. Write ``media_input.data`` to a temporary file.
        2. Extract frames via :func:`~src.model.media.extract_frames`.
        3. Preprocess each frame (resize 224×224, BGR→RGB, ImageNet normalisation).
        4. Run each frame through the model, apply softmax, take index 1 (deepfake).
        5. Mean-pool per-frame scores → ``confidence_score``.
        6. Assign label based on ``settings.confidence_threshold``.
        7. Record wall-clock ``duration_ms``.
        """
        start = time.perf_counter()

        # Determine a suffix from the filename so extract_frames picks the right path
        suffix = Path(media_input.filename).suffix or ".tmp"

        with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as tmp:
            tmp.write(media_input.data)
            tmp.flush()
            frames = extract_frames(tmp.name)

        if not frames:
            raise ValueError("No frames could be extracted from the provided media.")

        tensors = torch.stack([_preprocess_frame(f) for f in frames]).to(self._device)

        with torch.no_grad():
            logits = self._model(tensors)          # (N, 2)
            probs = F.softmax(logits, dim=1)       # (N, 2)
            frame_scores = probs[:, 1]             # deepfake class scores

        confidence_score = float(frame_scores.mean().item())
        label = "deepfake" if confidence_score >= settings.confidence_threshold else "real"

        duration_ms = (time.perf_counter() - start) * 1000.0

        return DetectionResult(
            confidence_score=confidence_score,
            label=label,
            duration_ms=duration_ms,
        )
