"""Deepfake detection engine using a pretrained HuggingFace model.

Uses prithivMLmods/deepfake-detector-model-v1 — fine-tuned on real/fake images,
no training required, downloads weights automatically on first run (~300MB).

Falls back to the standard timm engine if transformers is not installed.
"""

from __future__ import annotations

import tempfile
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch

from src.config import settings
from src.model.media import extract_frames
from src.models import DetectionResult, MediaInput

_HF_MODEL_ID = "prithivMLmods/deepfake-detector-model-v1"

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _preprocess(bgr: np.ndarray, size: int = 512) -> torch.Tensor:
    img = cv2.resize(bgr, (size, size))
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    norm = (rgb - _IMAGENET_MEAN) / _IMAGENET_STD
    return torch.from_numpy(norm.transpose(2, 0, 1)).unsqueeze(0)  # 1CHW


class HFDetectionEngine:
    """Inference engine backed by a HuggingFace deepfake classifier."""

    def __init__(self) -> None:
        try:
            from transformers import AutoImageProcessor, AutoModelForImageClassification
            print(f"[HFEngine] Loading {_HF_MODEL_ID} (downloads on first run)...")
            self._processor = AutoImageProcessor.from_pretrained(_HF_MODEL_ID)
            self._model = AutoModelForImageClassification.from_pretrained(_HF_MODEL_ID)
            self._model.eval()
            self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self._model.to(self._device)
            # Detect which label index is "fake"
            id2label = self._model.config.id2label
            self._fake_idx = next(
                (k for k, v in id2label.items() if "fake" in v.lower() or "deepfake" in v.lower()),
                1
            )
            print(f"[HFEngine] Ready. Fake label index: {self._fake_idx} ({id2label[self._fake_idx]})")
            self._ready = True
        except Exception as e:
            print(f"[HFEngine] Failed to load HF model: {e}. Falling back to timm engine.")
            self._ready = False

    def predict(self, media_input: MediaInput) -> DetectionResult:
        if not self._ready:
            from src.model.engine import DetectionEngine
            return DetectionEngine().predict(media_input)

        start = time.perf_counter()
        suffix = Path(media_input.filename).suffix or ".tmp"

        with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as tmp:
            tmp.write(media_input.data)
            tmp.flush()
            frames = extract_frames(tmp.name)

        if not frames:
            raise ValueError("No frames could be extracted.")

        # Sample up to 8 frames for speed
        step = max(1, len(frames) // 8)
        sampled = frames[::step][:8]

        scores = []
        for bgr in sampled:
            # Use HF processor for correct preprocessing
            import PIL.Image
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            pil_img = PIL.Image.fromarray(rgb)
            inputs = self._processor(images=pil_img, return_tensors="pt")
            inputs = {k: v.to(self._device) for k, v in inputs.items()}

            with torch.no_grad():
                logits = self._model(**inputs).logits
                probs = torch.softmax(logits, dim=1)
                scores.append(float(probs[0, self._fake_idx].item()))

        confidence_score = float(np.mean(scores))
        label = "deepfake" if confidence_score >= settings.confidence_threshold else "real"
        duration_ms = (time.perf_counter() - start) * 1000.0

        return DetectionResult(
            confidence_score=confidence_score,
            label=label,
            duration_ms=duration_ms,
        )
