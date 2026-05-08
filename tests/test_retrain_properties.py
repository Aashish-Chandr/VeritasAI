"""Property-based tests for retraining webhook idempotency.

**Validates: Requirements 9.5**

Heavy dependencies (cv2, timm, numpy, torch) are stubbed out via sys.modules
before any src.api import so the test can run without those packages installed.
"""

from __future__ import annotations

import json
import sys
import types
from unittest.mock import AsyncMock, MagicMock, patch

# ---------------------------------------------------------------------------
# Stub heavy optional dependencies before importing src.api
# ---------------------------------------------------------------------------

def _make_stub(name: str) -> types.ModuleType:
    mod = types.ModuleType(name)
    mod.__spec__ = None  # type: ignore[attr-defined]
    return mod


def _ensure_stub(name: str) -> types.ModuleType:
    if name not in sys.modules:
        sys.modules[name] = _make_stub(name)
    return sys.modules[name]


# cv2
_ensure_stub("cv2")

# timm
_timm = _ensure_stub("timm")
_ensure_stub("timm.models")
if not hasattr(_timm, "create_model"):
    _timm.create_model = MagicMock(return_value=MagicMock())  # type: ignore[attr-defined]

# numpy — stub the package AND its submodules that Hypothesis tries to import
if "numpy" not in sys.modules:
    _np = _make_stub("numpy")
    _np.array = MagicMock(return_value=[])  # type: ignore[attr-defined]
    _np.float32 = float  # type: ignore[attr-defined]
    _np.ndarray = object  # type: ignore[attr-defined]
    sys.modules["numpy"] = _np

# Hypothesis internally accesses numpy.random.seed — stub it as an attribute
# AND register it as a submodule so `import numpy.random` works.
_np_random = _make_stub("numpy.random")
_np_random.seed = MagicMock()  # type: ignore[attr-defined]
_np_random.get_state = MagicMock(return_value=None)  # type: ignore[attr-defined]
_np_random.set_state = MagicMock()  # type: ignore[attr-defined]
sys.modules["numpy.random"] = _np_random
sys.modules["numpy"].random = _np_random  # type: ignore[attr-defined]

for _np_sub in ("numpy.core", "numpy.core.multiarray"):
    if _np_sub not in sys.modules:
        sys.modules[_np_sub] = _make_stub(_np_sub)

# torch — needs torch.nn, torch.nn.functional, torch.device, torch.no_grad, etc.
if "torch" not in sys.modules:
    _torch = _make_stub("torch")
    _torch.device = MagicMock(return_value=MagicMock())  # type: ignore[attr-defined]
    _torch.no_grad = MagicMock(
        return_value=MagicMock(__enter__=MagicMock(), __exit__=MagicMock())
    )  # type: ignore[attr-defined]
    _torch.from_numpy = MagicMock(return_value=MagicMock())  # type: ignore[attr-defined]
    _torch.stack = MagicMock(return_value=MagicMock())  # type: ignore[attr-defined]
    _torch.load = MagicMock(return_value={})  # type: ignore[attr-defined]
    _torch.cuda = MagicMock()  # type: ignore[attr-defined]
    _torch.cuda.is_available = MagicMock(return_value=False)  # type: ignore[attr-defined]
    sys.modules["torch"] = _torch

    _torch_nn = _make_stub("torch.nn")
    _torch_nn.Module = object  # type: ignore[attr-defined]
    sys.modules["torch.nn"] = _torch_nn
    _torch.nn = _torch_nn  # type: ignore[attr-defined]

    _torch_nn_functional = _make_stub("torch.nn.functional")
    _torch_nn_functional.softmax = MagicMock(return_value=MagicMock())  # type: ignore[attr-defined]
    sys.modules["torch.nn.functional"] = _torch_nn_functional
    _torch_nn.functional = _torch_nn_functional  # type: ignore[attr-defined]

# ---------------------------------------------------------------------------
# Now safe to import src.api — do it once at module level to avoid
# Prometheus duplicate-metric errors when Hypothesis re-runs the test body.
# ---------------------------------------------------------------------------

from fastapi.testclient import TestClient
from hypothesis import given, settings as h_settings
from hypothesis import strategies as st

from src.api.app import create_app

# Build the app and client once for the entire test module.
_app = create_app()
_client = TestClient(_app, raise_server_exceptions=False)

# ---------------------------------------------------------------------------
# In-memory Redis mock
# ---------------------------------------------------------------------------

class _InMemoryRedis:
    """Minimal Redis mock backed by a plain dict for idempotency testing."""

    def __init__(self) -> None:
        self._store: dict[str, str] = {}

    def exists(self, key: str) -> bool:
        return key in self._store

    def setex(self, key: str, ttl: int, value: str) -> None:
        self._store[key] = value

    def reset(self) -> None:
        self._store.clear()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_airflow_mock() -> tuple[list[int], MagicMock]:
    """Return (call_log, mock_httpx_AsyncClient_class) that counts POST calls.

    The mock_response.raise_for_status() must be a regular (non-async) callable
    because httpx's AsyncClient.post returns a Response object (not a coroutine),
    and raise_for_status() is a sync method on that response.
    """
    call_log: list[int] = []

    # Sync response mock — raise_for_status is a plain method
    mock_response = MagicMock()
    mock_response.raise_for_status = MagicMock()

    # AsyncMock for the post() call — returns the sync response mock
    mock_post = AsyncMock(return_value=mock_response)

    def _counting_post(*args, **kwargs):
        call_log.append(1)
        return mock_post(*args, **kwargs)

    mock_async_client = MagicMock()
    mock_async_client.post = _counting_post
    mock_async_client.__aenter__ = AsyncMock(return_value=mock_async_client)
    mock_async_client.__aexit__ = AsyncMock(return_value=None)

    mock_client_class = MagicMock(return_value=mock_async_client)
    return call_log, mock_client_class


def _post_retrain(client: TestClient, alert_id: str) -> int:
    """POST /retrain with the given alert_id; return HTTP status code."""
    payload = json.dumps({
        "alert_id": alert_id,
        "metric_name": "psi",
        "observed": 0.25,
    })
    response = client.post(
        "/retrain",
        content=payload,
        headers={"Content-Type": "application/json"},
    )
    return response.status_code


def _settings_patch() -> dict:
    """Return keyword args for patching settings in routes."""
    return {
        "retrain_webhook_secret": "",
        "airflow_url": "http://airflow-test:8080",
        "retrain_dag_id": "deepfake_retrain",
        "max_file_bytes": 100 * 1024 * 1024,
    }


# ---------------------------------------------------------------------------
# Property 8: Invoking the retraining webhook N times with the same alert_id
# results in exactly one completed training run.
# ---------------------------------------------------------------------------

@given(
    alert_id=st.text(
        alphabet=st.characters(whitelist_categories=("Lu", "Ll", "Nd"), whitelist_characters="-_"),
        min_size=1,
        max_size=64,
    ),
    n=st.integers(min_value=1, max_value=10),
)
@h_settings(max_examples=100)
def test_retrain_idempotency_property(alert_id: str, n: int) -> None:
    """**Validates: Requirements 9.5**

    Property 8: Invoking the retraining webhook N times with the same alert_id
    results in exactly one completed training run (Airflow trigger called once).
    """
    redis_mock = _InMemoryRedis()
    call_log, mock_client_class = _make_airflow_mock()

    cfg = _settings_patch()
    with patch("src.api.routes._get_redis", return_value=redis_mock), \
         patch("src.api.routes.settings") as mock_settings, \
         patch("src.api.routes.httpx.AsyncClient", mock_client_class):
        for attr, val in cfg.items():
            setattr(mock_settings, attr, val)

        for _ in range(n):
            _post_retrain(_client, alert_id)

    # Regardless of N, the Airflow trigger must have been called at most once.
    trigger_count = len(call_log)
    assert trigger_count <= 1, (
        f"Airflow trigger called {trigger_count} times for alert_id={alert_id!r} "
        f"with N={n} invocations; expected at most 1"
    )


# ---------------------------------------------------------------------------
# Concrete examples
# ---------------------------------------------------------------------------

def test_retrain_n1_triggers_exactly_once() -> None:
    """N=1: exactly 1 trigger call."""
    redis_mock = _InMemoryRedis()
    call_log, mock_client_class = _make_airflow_mock()

    cfg = _settings_patch()
    with patch("src.api.routes._get_redis", return_value=redis_mock), \
         patch("src.api.routes.settings") as mock_settings, \
         patch("src.api.routes.httpx.AsyncClient", mock_client_class):
        for attr, val in cfg.items():
            setattr(mock_settings, attr, val)

        status = _post_retrain(_client, "alert-n1-test")

    assert status == 202, f"Expected 202 Accepted, got {status}"
    assert len(call_log) == 1, f"Expected 1 trigger call, got {len(call_log)}"


def test_retrain_n5_deduplicates() -> None:
    """N=5: exactly 1 trigger call (4 are deduplicated)."""
    redis_mock = _InMemoryRedis()
    call_log, mock_client_class = _make_airflow_mock()

    cfg = _settings_patch()
    with patch("src.api.routes._get_redis", return_value=redis_mock), \
         patch("src.api.routes.settings") as mock_settings, \
         patch("src.api.routes.httpx.AsyncClient", mock_client_class):
        for attr, val in cfg.items():
            setattr(mock_settings, attr, val)

        statuses = [_post_retrain(_client, "alert-dedup-test") for _ in range(5)]

    # First call: 202 accepted; subsequent calls: 200 already_processed
    assert statuses[0] == 202, f"First call should be 202, got {statuses[0]}"
    for s in statuses[1:]:
        assert s == 200, f"Expected 200 (already_processed) but got {s}"
    assert len(call_log) == 1, f"Expected exactly 1 trigger call, got {len(call_log)}"


def test_retrain_different_alert_ids_each_trigger_once() -> None:
    """Different alert_ids: each triggers exactly once."""
    redis_mock = _InMemoryRedis()
    call_log, mock_client_class = _make_airflow_mock()

    alert_ids = ["alert-X", "alert-Y", "alert-Z"]

    cfg = _settings_patch()
    with patch("src.api.routes._get_redis", return_value=redis_mock), \
         patch("src.api.routes.settings") as mock_settings, \
         patch("src.api.routes.httpx.AsyncClient", mock_client_class):
        for attr, val in cfg.items():
            setattr(mock_settings, attr, val)

        for aid in alert_ids:
            _post_retrain(_client, aid)

    # Each unique alert_id triggers exactly once → total = len(alert_ids)
    assert len(call_log) == len(alert_ids), (
        f"Expected {len(alert_ids)} trigger calls (one per alert_id), got {len(call_log)}"
    )
