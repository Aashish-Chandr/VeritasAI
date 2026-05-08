"""Application settings loaded from environment variables via pydantic-settings."""

from __future__ import annotations

from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central configuration for the deepfake detection system.

    All values can be overridden via environment variables (case-insensitive).
    """

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- Model ---
    model_arch: Literal["vit_base_patch16_224", "efficientnetv2_s"] = "vit_base_patch16_224"
    model_weights_path: str = ""  # local path or S3 URI; empty = use timm pretrained
    frame_sample_rate: int = Field(default=5, gt=0, description="Sample every N-th frame from video.")
    confidence_threshold: float = Field(default=0.5, ge=0.0, le=1.0)

    # --- API ---
    max_file_bytes: int = Field(default=100 * 1024 * 1024, gt=0, description="Max upload size (bytes).")
    api_host: str = "0.0.0.0"
    api_port: int = Field(default=8000, gt=0, lt=65536)

    # --- Storage / DVC ---
    s3_bucket: str = "s3://deepfake-detection-data"
    s3_region: str = "us-east-1"

    # --- MLflow ---
    mlflow_tracking_uri: str = "http://localhost:5000"
    mlflow_experiment_name: str = "deepfake-detection"
    mlflow_model_name: str = "deepfake-detector"

    # --- Drift monitoring ---
    drift_window_size: int = Field(default=1000, gt=0)
    drift_threshold: float = Field(default=0.2, ge=0.0)
    drift_snapshot_backend: Literal["s3", "local"] = "local"
    drift_snapshot_path: str = "drift_snapshots/"

    # --- Kubernetes / deployment ---
    k8s_namespace: str = "deepfake-detection"
    canary_initial_weight: float = Field(default=0.10, ge=0.0, le=1.0)
    canary_observation_seconds: int = Field(default=900, gt=0)  # 15 minutes

    # --- Retraining ---
    retrain_auc_threshold: float = Field(default=0.90, ge=0.0, le=1.0)
    retrain_webhook_secret: str = ""  # HMAC secret for webhook validation

    # --- Redis (idempotency store) ---
    redis_url: str = "redis://localhost:6379/0"


# Module-level singleton — import and use directly.
settings = Settings()
