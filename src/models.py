"""Shared Pydantic data models for the deepfake detection system."""

from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field


class MediaInput(BaseModel):
    """Represents a media file submitted for deepfake detection."""

    filename: str
    content_type: str  # e.g. "image/jpeg", "video/mp4"
    data: bytes = Field(default=b"", exclude=True)


class DetectionResult(BaseModel):
    """Result returned by the Detection Engine for a single media input."""

    confidence_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Probability that the media is a deepfake, in [0.0, 1.0].",
    )
    label: Literal["real", "deepfake"]
    duration_ms: float = Field(..., gt=0.0, description="Wall-clock inference time in milliseconds.")


class DriftAlert(BaseModel):
    """Structured alert emitted when a drift metric exceeds its threshold."""

    metric_name: str
    observed: float
    threshold: float
    window_size: int
    utc_timestamp: datetime = Field(default_factory=datetime.utcnow)


class LoopState(BaseModel):
    """Current state of the autonomous MLOps self-healing loop."""

    state: Literal["idle", "retraining", "canary", "failed"] = "idle"
    updated_at: datetime = Field(default_factory=datetime.utcnow)
    details: Optional[str] = None
