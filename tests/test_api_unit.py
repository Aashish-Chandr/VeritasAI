"""Unit tests for API error paths.

Tests HTTP 413 on oversized file, HTTP 500 on engine exception,
500 response sanitization, and /health endpoint.

Validates: Requirements 4.2, 4.4, 4.5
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
# Import app once at module level to avoid Prometheus duplicate-metric errors
# ---------------------------------------------------------------------------

from fastapi.testclient import TestClient  # noqa: E402

from src.api.app import create_app  # noqa: E402
from src.config import settings  # noqa: E402

_app = create_app()
_client = TestClient(_app, raise_server_exceptions=False)


# ---------------------------------------------------------------------------
# /detect — HTTP 413 on oversized file
# ---------------------------------------------------------------------------


def test_detect_returns_413_on_oversized_file() -> None:
    """POST /detect with a file exceeding max_file_bytes returns HTTP 413."""
    oversized_data = b"x" * (settings.max_file_bytes + 1)
    response = _client.post(
        "/detect",
        files={"file": ("big.jpg", io.BytesIO(oversized_data), "image/jpeg")},
    )
    assert response.status_code == 413


# ---------------------------------------------------------------------------
# /detect — HTTP 500 on engine exception
# ---------------------------------------------------------------------------


def test_detect_returns_500_on_engine_exception() -> None:
    """POST /detect returns HTTP 500 when engine.predict raises RuntimeError."""
    with patch("src.api.routes._engine") as mock_engine:
        mock_engine.predict.side_effect = RuntimeError("GPU exploded")
        response = _client.post(
            "/detect",
            files={"file": ("test.jpg", io.BytesIO(b"fake-image"), "image/jpeg")},
        )
    assert response.status_code == 500


def test_detect_500_response_is_sanitized() -> None:
    """HTTP 500 response body must NOT expose the internal error message."""
    internal_message = "GPU exploded with secret details"
    with patch("src.api.routes._engine") as mock_engine:
        mock_engine.predict.side_effect = RuntimeError(internal_message)
        response = _client.post(
            "/detect",
            files={"file": ("test.jpg", io.BytesIO(b"fake-image"), "image/jpeg")},
        )
    assert response.status_code == 500
    body = response.text
    assert internal_message not in body
    assert "Internal server error" in body


# ---------------------------------------------------------------------------
# /health
# ---------------------------------------------------------------------------


def test_health_returns_200() -> None:
    """GET /health returns HTTP 200."""
    response = _client.get("/health")
    assert response.status_code == 200


def test_health_response_has_status_ok() -> None:
    """GET /health response JSON contains {"status": "ok"}."""
    response = _client.get("/health")
    data = response.json()
    assert data.get("status") == "ok"


def test_health_response_has_loop_state() -> None:
    """GET /health response JSON contains a 'loop_state' key."""
    response = _client.get("/health")
    data = response.json()
    assert "loop_state" in data
