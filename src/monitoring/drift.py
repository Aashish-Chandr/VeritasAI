"""Drift monitoring: sliding-window PSI and Jensen-Shannon divergence."""

from __future__ import annotations

import json
from collections import deque
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Callable, List, Optional

import numpy as np
from scipy.spatial.distance import jensenshannon

from src.config import settings
from src.models import DriftAlert

from pydantic import BaseModel, Field

_EPSILON = 1e-8
_N_BINS = 10
_BIN_EDGES = np.linspace(0.0, 1.0, _N_BINS + 1)


class DriftHealthFailureAlert(BaseModel):
    """Alert emitted when drift evaluation has failed consecutively 5 or more times."""

    consecutive_failures: int
    last_error: str
    utc_timestamp: datetime = Field(default_factory=datetime.utcnow)


class DriftReport(BaseModel):
    """Summary of a single drift evaluation pass."""

    psi: float
    js_divergence: float
    window_size: int
    alerts: List[DriftAlert] = Field(default_factory=list)
    evaluated_at: datetime = Field(default_factory=datetime.utcnow)


def _uniform_reference() -> np.ndarray:
    """Return a uniform distribution over _N_BINS bins (each bin = 1/N_BINS)."""
    dist = np.ones(_N_BINS, dtype=float) / _N_BINS
    return dist


def _to_distribution(values: np.ndarray) -> np.ndarray:
    """Bin *values* into _N_BINS bins over [0, 1] and return normalised proportions."""
    counts, _ = np.histogram(values, bins=_BIN_EDGES)
    total = counts.sum()
    if total == 0:
        return np.ones(_N_BINS, dtype=float) / _N_BINS
    return counts.astype(float) / total


def _compute_psi(expected: np.ndarray, actual: np.ndarray) -> float:
    """Population Stability Index: sum((actual - expected) * ln(actual / expected))."""
    # Replace zeros with epsilon to avoid log(0)
    e = np.where(expected < _EPSILON, _EPSILON, expected)
    a = np.where(actual < _EPSILON, _EPSILON, actual)
    return float(np.sum((a - e) * np.log(a / e)))


class DriftMonitor:
    """Monitors confidence-score drift using a sliding window buffer."""

    def __init__(self, reference_distribution: Optional[List[float]] = None) -> None:
        self._window: deque[float] = deque(maxlen=settings.drift_window_size)
        self._consecutive_failures: int = 0
        self._health_failure_callback: Optional[Callable[[DriftHealthFailureAlert], None]] = None

        if reference_distribution is not None:
            ref = np.array(reference_distribution, dtype=float)
            total = ref.sum()
            self._reference = ref / total if total > 0 else _uniform_reference()
        else:
            self._reference = _uniform_reference()

    def add_score(self, score: float) -> None:
        """Append a confidence score to the sliding window."""
        self._window.append(score)

    def set_health_failure_callback(self, callback: Callable[[DriftHealthFailureAlert], None]) -> None:
        """Register a callback to be invoked when consecutive evaluation failures reach 5."""
        self._health_failure_callback = callback

    def evaluate(self) -> DriftReport:
        """Compute PSI and JS divergence; emit alerts for metrics above threshold."""
        try:
            report = self._evaluate_internal()
            self._consecutive_failures = 0
            return report
        except Exception as exc:
            self._consecutive_failures += 1
            if self._consecutive_failures >= 5 and self._health_failure_callback is not None:
                alert = DriftHealthFailureAlert(
                    consecutive_failures=self._consecutive_failures,
                    last_error=str(exc),
                )
                self._health_failure_callback(alert)
            raise

    def _evaluate_internal(self) -> DriftReport:
        """Compute PSI and JS divergence; emit alerts for metrics above threshold."""
        window_arr = np.array(list(self._window), dtype=float)
        actual = _to_distribution(window_arr)

        psi_value = _compute_psi(self._reference, actual)
        js_value = float(jensenshannon(self._reference, actual))

        alerts: List[DriftAlert] = []
        now = datetime.utcnow()

        if psi_value > settings.drift_threshold:
            alerts.append(
                DriftAlert(
                    metric_name="psi",
                    observed=psi_value,
                    threshold=settings.drift_threshold,
                    window_size=len(self._window),
                    utc_timestamp=now,
                )
            )

        if js_value > settings.drift_threshold:
            alerts.append(
                DriftAlert(
                    metric_name="js_divergence",
                    observed=js_value,
                    threshold=settings.drift_threshold,
                    window_size=len(self._window),
                    utc_timestamp=now,
                )
            )

        return DriftReport(
            psi=psi_value,
            js_divergence=js_value,
            window_size=len(self._window),
            alerts=alerts,
            evaluated_at=now,
        )

    def get_window_size(self) -> int:
        """Return the current number of scores in the sliding window."""
        return len(self._window)


def persist_snapshot(report: DriftReport) -> str:
    """Persist a DriftReport snapshot to the configured storage backend.

    Generates a timestamped JSON file and writes it to either S3 or local
    storage depending on ``settings.drift_snapshot_backend``.

    For S3: 30-day retention is handled by an S3 lifecycle policy configured
    on the bucket (e.g. ``Expiration.Days = 30``).  No TTL logic is needed
    here — boto3 simply uploads the object.

    For local: files older than 30 days in the same directory are deleted
    automatically after each write.

    Args:
        report: The DriftReport to persist.

    Returns:
        The storage path — an ``s3://`` URI for S3 or an absolute/relative
        local file path for local storage.
    """
    timestamp = datetime.now(tz=timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    filename = f"drift_snapshot_{timestamp}.json"
    payload = report.model_dump_json()

    backend = settings.drift_snapshot_backend
    base_path = settings.drift_snapshot_path

    if backend == "s3":
        # Import boto3 lazily to avoid a hard dependency when S3 is not used.
        import boto3  # type: ignore[import]

        # Derive bucket name and key prefix from the configured S3 URI or plain path.
        # Accepts either "s3://bucket-name/prefix/" or "bucket-name/prefix/".
        raw = base_path
        if raw.startswith("s3://"):
            raw = raw[len("s3://"):]
        parts = raw.split("/", 1)
        bucket = parts[0]
        prefix = parts[1] if len(parts) > 1 else ""

        key = f"{prefix}{filename}"
        s3 = boto3.client("s3")
        s3.put_object(Bucket=bucket, Key=key, Body=payload.encode("utf-8"), ContentType="application/json")
        storage_path = f"s3://{bucket}/{key}"

    else:  # local
        dest_dir = Path(base_path)
        dest_dir.mkdir(parents=True, exist_ok=True)

        file_path = dest_dir / filename
        file_path.write_text(payload, encoding="utf-8")

        # Clean up snapshots older than 30 days.
        cutoff = datetime.now(tz=timezone.utc) - timedelta(days=30)
        for existing in dest_dir.glob("drift_snapshot_*.json"):
            mtime = datetime.fromtimestamp(existing.stat().st_mtime, tz=timezone.utc)
            if mtime < cutoff:
                existing.unlink(missing_ok=True)

        storage_path = str(file_path)

    return storage_path
