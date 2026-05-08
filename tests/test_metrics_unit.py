"""Unit tests for Prometheus metrics instrumentation.

Asserts that all three metric families (requests_total, duration_seconds,
confidence_score) are registered and increment/observe correctly.

Validates: Requirements 7.1
"""

from __future__ import annotations

import io
import sys
import types
from unittest.mock import MagicMock, patch

# ---------------------------------------------------------------------------
# Stub heavy optional dependencies before importing src.api
# ---------------------------------------------------------------------------


def _make_stub(name: str) -> types.ModuleType:
    mod = types.ModuleType(name)
    mod.__spec__ = None  # type: ignore[attr-defined]
    return mod


for _dep in ("cv2", "timm", "timm.models"):
    if _dep not in sys.modules:
        sys.modules[_dep] = _make_stub(_dep)

_timm_stub = sys.modules["timm"]
if not hasattr(_timm_stub, "create_model"):
    _timm_stub.create_model = MagicMock(return_value=MagicMock())  # type: ignore[attr-defined]

# ---------------------------------------------------------------------------
# Import app/client once at module level to avoid duplicate-metric errors
# ---------------------------------------------------------------------------

import prometheus_client  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from src.api.app import create_app  # noqa: E402
from src.api.routes import CONFIDENCE_SCORE, REQUEST_DURATION, REQUESTS_TOTAL  # noqa: E402
from src.config import settings  # noqa: E402
from src.models import DetectionResult  # noqa: E402

_app = create_app()
_client = TestClient(_app, raise_server_exceptions=False)


# ---------------------------------------------------------------------------
# Helper: read a sample value from the Prometheus registry
# ---------------------------------------------------------------------------


def _get_metric_names() -> set[str]:
    """Return the set of metric names currently registered."""
    return {m.name for m in prometheus_client.REGISTRY.collect()}


def _counter_value(counter, **labels) -> float:
    """Return the current value of a labelled Counter."""
    return counter.labels(**labels)._value.get()


def _histogram_sample_count(histogram) -> float:
    """Return the total _count sample across all label sets for a Histogram."""
    total = 0.0
    for metric in histogram.collect():
        for sample in metric.samples:
            if sample.name.endswith("_count"):
                total += sample.value
    return total


# ---------------------------------------------------------------------------
# 1. Registration tests
# ---------------------------------------------------------------------------


def test_requests_total_counter_registered() -> None:
    """REQUESTS_TOTAL counter must be registered in the prometheus_client registry.

    prometheus_client stores Counter metrics under the base name (without the
    automatic '_total' suffix), so we check for 'deepfake_requests'.
    """
    names = _get_metric_names()
    # prometheus_client strips '_total' from the stored metric name for Counters
    assert "deepfake_requests" in names


def test_request_duration_histogram_registered() -> None:
    """REQUEST_DURATION histogram must be registered in the prometheus_client registry."""
    names = _get_metric_names()
    assert "deepfake_request_duration_seconds" in names


def test_confidence_score_histogram_registered() -> None:
    """CONFIDENCE_SCORE histogram must be registered in the prometheus_client registry."""
    names = _get_metric_names()
    assert "deepfake_confidence_score" in names


# ---------------------------------------------------------------------------
# 2. Increment / observe tests
# ---------------------------------------------------------------------------


def test_requests_total_increments_on_success() -> None:
    """POST /detect with a valid file increments REQUESTS_TOTAL{status='success'}."""
    mock_result = DetectionResult(
        confidence_score=0.3,
        label="real",
        duration_ms=10.0,
    )
    before = _counter_value(REQUESTS_TOTAL, status="success")

    with patch("src.api.routes._engine") as mock_engine:
        mock_engine.predict.return_value = mock_result
        response = _client.post(
            "/detect",
            files={"file": ("test.jpg", io.BytesIO(b"fake-image"), "image/jpeg")},
        )

    assert response.status_code == 200
    after = _counter_value(REQUESTS_TOTAL, status="success")
    assert after == before + 1.0


def test_requests_total_increments_on_413() -> None:
    """POST /detect with an oversized file increments REQUESTS_TOTAL{status='rejected'}."""
    oversized_data = b"x" * (settings.max_file_bytes + 1)
    before = _counter_value(REQUESTS_TOTAL, status="rejected")

    response = _client.post(
        "/detect",
        files={"file": ("big.jpg", io.BytesIO(oversized_data), "image/jpeg")},
    )

    assert response.status_code == 413
    after = _counter_value(REQUESTS_TOTAL, status="rejected")
    assert after == before + 1.0


def test_requests_total_increments_on_500() -> None:
    """POST /detect when engine raises an exception increments REQUESTS_TOTAL{status='error'}."""
    before = _counter_value(REQUESTS_TOTAL, status="error")

    with patch("src.api.routes._engine") as mock_engine:
        mock_engine.predict.side_effect = RuntimeError("GPU exploded")
        response = _client.post(
            "/detect",
            files={"file": ("test.jpg", io.BytesIO(b"fake-image"), "image/jpeg")},
        )

    assert response.status_code == 500
    after = _counter_value(REQUESTS_TOTAL, status="error")
    assert after == before + 1.0


def test_confidence_score_observed_on_success() -> None:
    """POST /detect with a valid result causes CONFIDENCE_SCORE histogram to record an observation."""
    mock_result = DetectionResult(
        confidence_score=0.75,
        label="deepfake",
        duration_ms=15.0,
    )
    before = _histogram_sample_count(CONFIDENCE_SCORE)

    with patch("src.api.routes._engine") as mock_engine:
        mock_engine.predict.return_value = mock_result
        response = _client.post(
            "/detect",
            files={"file": ("test.jpg", io.BytesIO(b"fake-image"), "image/jpeg")},
        )

    assert response.status_code == 200
    after = _histogram_sample_count(CONFIDENCE_SCORE)
    assert after == before + 1.0
