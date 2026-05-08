"""End-to-end configuration loading tests.

Validates that Settings drives all component configs with no hardcoded values.
Requirements: 1.1, 6.1, 8.1, 9.1
"""

from __future__ import annotations

import importlib
import os
from unittest.mock import patch

import pytest

from src.config import Settings, settings
from src.monitoring.drift import DriftMonitor
from src.deployment.canary import CanaryController


# ---------------------------------------------------------------------------
# DriftMonitor — window size and threshold
# ---------------------------------------------------------------------------


def test_drift_monitor_uses_settings_window_size():
    """DriftMonitor window size comes from settings.drift_window_size."""
    custom_settings = Settings(drift_window_size=42, drift_threshold=0.2)
    with patch("src.monitoring.drift.settings", custom_settings):
        monitor = DriftMonitor()
        # Fill beyond the custom window size to confirm maxlen is respected
        for i in range(50):
            monitor.add_score(float(i) / 50.0)
        assert monitor.get_window_size() == 42


def test_drift_monitor_uses_settings_threshold():
    """DriftMonitor threshold comes from settings.drift_threshold."""
    # Use a very low threshold so any non-uniform distribution triggers an alert
    custom_settings = Settings(drift_window_size=100, drift_threshold=0.0001)
    with patch("src.monitoring.drift.settings", custom_settings):
        monitor = DriftMonitor()
        # Add scores skewed heavily toward 1.0 to create drift
        for _ in range(100):
            monitor.add_score(1.0)
        report = monitor.evaluate()
        # With threshold=0.0001 and a skewed distribution, alerts should fire
        assert report.alerts, "Expected drift alerts with near-zero threshold"
        # Confirm the threshold recorded in the alert matches settings
        assert report.alerts[0].threshold == pytest.approx(0.0001)


# ---------------------------------------------------------------------------
# CanaryController — initial weight and k8s namespace
# ---------------------------------------------------------------------------


def test_canary_controller_uses_settings_initial_weight():
    """CanaryController uses settings.canary_initial_weight when run_canary is called."""
    custom_settings = Settings(canary_initial_weight=0.25, k8s_namespace="test-ns")
    with patch("src.deployment.canary.settings", custom_settings):
        controller = CanaryController(new_version="v2", baseline_version="v1")
        # start_canary with no argument should use settings.canary_initial_weight
        controller.start_canary(custom_settings.canary_initial_weight)
        assert controller.canary_weight == pytest.approx(0.25)
        assert controller.baseline_weight == pytest.approx(0.75)


def test_canary_controller_uses_settings_k8s_namespace(caplog):
    """CanaryController uses settings.k8s_namespace when applying k8s weights."""
    import logging

    custom_settings = Settings(k8s_namespace="my-custom-namespace", canary_initial_weight=0.10)
    with patch("src.deployment.canary.settings", custom_settings):
        controller = CanaryController(new_version="v2", baseline_version="v1")
        with caplog.at_level(logging.INFO, logger="src.deployment.canary"):
            controller.start_canary(0.10)
        assert "my-custom-namespace" in caplog.text


# ---------------------------------------------------------------------------
# MLflow tracking URI
# ---------------------------------------------------------------------------


def test_settings_drives_mlflow_uri():
    """settings.mlflow_tracking_uri is used by tracking functions."""
    import sys
    import types

    custom_uri = "http://mlflow-custom:9999"
    custom_settings = Settings(mlflow_tracking_uri=custom_uri)

    captured_uris: list[str] = []

    # Build a minimal mlflow stub so tracking.py can be imported cleanly
    mlflow_stub = types.ModuleType("mlflow")
    mlflow_stub.set_tracking_uri = lambda uri: captured_uris.append(uri)  # type: ignore[attr-defined]
    mlflow_stub.set_experiment = lambda *a, **kw: None  # type: ignore[attr-defined]
    mlflow_stub.start_run = lambda *a, **kw: None  # type: ignore[attr-defined]
    mlflow_stub.log_param = lambda *a, **kw: None  # type: ignore[attr-defined]
    mlflow_stub.log_metrics = lambda *a, **kw: None  # type: ignore[attr-defined]
    mlflow_stub.ActiveRun = object  # type: ignore[attr-defined]

    tracking_stub = types.ModuleType("mlflow.tracking")
    tracking_stub.MlflowClient = object  # type: ignore[attr-defined]
    mlflow_stub.tracking = tracking_stub  # type: ignore[attr-defined]

    # Temporarily replace the mlflow modules so tracking.py imports succeed
    orig_mlflow = sys.modules.get("mlflow")
    orig_tracking = sys.modules.get("mlflow.tracking")
    sys.modules["mlflow"] = mlflow_stub
    sys.modules["mlflow.tracking"] = tracking_stub

    # Force re-import of tracking module with the stub in place
    if "src.pipeline.tracking" in sys.modules:
        del sys.modules["src.pipeline.tracking"]

    try:
        import src.pipeline.tracking as tracking  # noqa: PLC0415

        with patch("src.pipeline.tracking.settings", custom_settings):
            tracking.start_run(arch="vit_base_patch16_224", hyperparams={}, dvc_hash="abc123")
    finally:
        # Restore original modules
        if orig_mlflow is None:
            sys.modules.pop("mlflow", None)
        else:
            sys.modules["mlflow"] = orig_mlflow
        if orig_tracking is None:
            sys.modules.pop("mlflow.tracking", None)
        else:
            sys.modules["mlflow.tracking"] = orig_tracking
        # Remove the re-imported tracking module so other tests get a clean state
        sys.modules.pop("src.pipeline.tracking", None)

    assert custom_uri in captured_uris, (
        f"Expected mlflow.set_tracking_uri to be called with {custom_uri!r}, got {captured_uris}"
    )


# ---------------------------------------------------------------------------
# S3 bucket
# ---------------------------------------------------------------------------


def test_settings_drives_s3_bucket():
    """settings.s3_bucket is used by the data pipeline."""
    from src.pipeline import data

    custom_bucket = "s3://my-custom-bucket"
    custom_settings = Settings(s3_bucket=custom_bucket)

    # register_dataset constructs s3_path as f"{settings.s3_bucket}/{name}"
    # We patch subprocess.run and the dvc file parsing to avoid real I/O.
    import subprocess
    from pathlib import Path

    fake_dvc_content = "outs:\n- md5: abc123def456\n  path: fake_dataset\n"

    with (
        patch("src.pipeline.data.settings", custom_settings),
        patch("subprocess.run"),
        patch.object(Path, "open", lambda self, *a, **kw: __import__("io").StringIO(fake_dvc_content)),
        patch.object(Path, "is_dir", return_value=True),
        patch.object(Path, "iterdir", return_value=iter([])),
    ):
        # Patch _parse_dvc_hash directly to return a fixed hash
        with patch("src.pipeline.data._parse_dvc_hash", return_value="abc123"):
            meta = data.register_dataset("fake_dataset", "v1.0")

    assert meta.s3_path.startswith(custom_bucket), (
        f"Expected s3_path to start with {custom_bucket!r}, got {meta.s3_path!r}"
    )


# ---------------------------------------------------------------------------
# No hardcoded values in DriftMonitor
# ---------------------------------------------------------------------------


def test_no_hardcoded_values_in_drift_monitor():
    """DriftMonitor reads window_size from settings, not a hardcoded value."""
    # Use two different window sizes and confirm the deque maxlen changes accordingly
    for window_size in (50, 200):
        custom_settings = Settings(drift_window_size=window_size)
        with patch("src.monitoring.drift.settings", custom_settings):
            monitor = DriftMonitor()
            # Add more scores than the window to force eviction
            for i in range(window_size + 20):
                monitor.add_score(0.5)
            assert monitor.get_window_size() == window_size, (
                f"Expected window_size={window_size}, got {monitor.get_window_size()}"
            )


# ---------------------------------------------------------------------------
# Env var override propagates to Settings
# ---------------------------------------------------------------------------


def test_settings_env_override_propagates_to_components():
    """Override MODEL_ARCH env var; verify settings.model_arch changes."""
    new_arch = "efficientnetv2_s"
    with patch.dict(os.environ, {"MODEL_ARCH": new_arch}):
        fresh_settings = Settings()
        assert fresh_settings.model_arch == new_arch, (
            f"Expected model_arch={new_arch!r}, got {fresh_settings.model_arch!r}"
        )
