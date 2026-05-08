"""Property-based tests for API response schema invariants.

**Validates: Requirements 4.1, 1.2**

Heavy dependencies (cv2, timm) are stubbed out via sys.modules before any
src.api import so the test can run without those packages installed.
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

# timm.create_model must be callable
_timm_stub = sys.modules["timm"]
if not hasattr(_timm_stub, "create_model"):
    _timm_stub.create_model = MagicMock(return_value=MagicMock())  # type: ignore[attr-defined]

# ---------------------------------------------------------------------------
# Now safe to import src.api — do it once at module level to avoid
# Prometheus duplicate-metric errors when Hypothesis re-runs the test body.
# ---------------------------------------------------------------------------

import pytest
from fastapi.testclient import TestClient
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from src.api.app import create_app
from src.models import DetectionResult

# Build the app and client once for the entire test module.
_app = create_app()
_client = TestClient(_app, raise_server_exceptions=False)

# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------

valid_confidence = st.floats(
    min_value=0.0,
    max_value=1.0,
    allow_nan=False,
    allow_infinity=False,
)

valid_label = st.sampled_from(["real", "deepfake"])

valid_duration_ms = st.floats(
    min_value=1e-9,
    max_value=1e6,
    allow_nan=False,
    allow_infinity=False,
)


# ---------------------------------------------------------------------------
# Property 5 (Pydantic layer): DetectionResult schema invariants hold for
# any valid combination of confidence_score, label, and duration_ms.
# ---------------------------------------------------------------------------


@given(
    confidence_score=valid_confidence,
    label=valid_label,
    duration_ms=valid_duration_ms,
)
@settings(max_examples=500)
def test_detection_result_schema_invariants(
    confidence_score: float,
    label: str,
    duration_ms: float,
) -> None:
    """**Validates: Requirements 4.1, 1.2**

    Property 5: Every DetectionResult constructed with valid inputs satisfies:
      - confidence_score ∈ [0, 1]
      - label ∈ {"real", "deepfake"}
      - duration_ms > 0
    """
    result = DetectionResult(
        confidence_score=confidence_score,
        label=label,
        duration_ms=duration_ms,
    )

    assert 0.0 <= result.confidence_score <= 1.0, (
        f"confidence_score={result.confidence_score} out of [0, 1]"
    )
    assert result.label in {"real", "deepfake"}, (
        f"label={result.label!r} not in {{'real', 'deepfake'}}"
    )
    assert result.duration_ms > 0, (
        f"duration_ms={result.duration_ms} must be > 0"
    )


# ---------------------------------------------------------------------------
# Property 5 (API layer): POST /detect response JSON satisfies schema
# invariants for any valid DetectionResult returned by the engine.
# ---------------------------------------------------------------------------


@given(
    confidence_score=valid_confidence,
    label=valid_label,
    duration_ms=valid_duration_ms,
)
@settings(max_examples=200)
def test_detect_endpoint_response_schema_invariants(
    confidence_score: float,
    label: str,
    duration_ms: float,
) -> None:
    """**Validates: Requirements 4.1, 1.2**

    Property 5 (API layer): For any valid DetectionResult the engine returns,
    the POST /detect response JSON must contain:
      - confidence_score ∈ [0, 1]
      - label ∈ {"real", "deepfake"}
      - duration_ms > 0
    """
    mock_result = DetectionResult(
        confidence_score=confidence_score,
        label=label,
        duration_ms=duration_ms,
    )

    with patch("src.api.routes._engine") as mock_engine:
        mock_engine.predict.return_value = mock_result

        response = _client.post(
            "/detect",
            files={"file": ("test.jpg", io.BytesIO(b"fake-image-data"), "image/jpeg")},
        )

    assert response.status_code == 200, (
        f"Expected 200, got {response.status_code}: {response.text}"
    )

    data = response.json()

    assert "confidence_score" in data, "Response missing 'confidence_score'"
    assert "label" in data, "Response missing 'label'"
    assert "duration_ms" in data, "Response missing 'duration_ms'"

    assert 0.0 <= data["confidence_score"] <= 1.0, (
        f"confidence_score={data['confidence_score']} out of [0, 1]"
    )
    assert data["label"] in {"real", "deepfake"}, (
        f"label={data['label']!r} not in {{'real', 'deepfake'}}"
    )
    assert data["duration_ms"] > 0, (
        f"duration_ms={data['duration_ms']} must be > 0"
    )
