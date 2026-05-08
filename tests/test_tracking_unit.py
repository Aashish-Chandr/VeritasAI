"""Unit tests for MLflow tracking helpers.

**Validates: Requirements 3.1, 3.2**
"""

from __future__ import annotations

import sys
import types
from unittest.mock import MagicMock, call, patch


# ---------------------------------------------------------------------------
# Inject mlflow stubs before importing src.pipeline.tracking
# ---------------------------------------------------------------------------

def _ensure_mlflow_stubs() -> None:
    """Insert minimal mlflow stubs so tracking.py can be imported without a real MLflow install."""
    if "mlflow" not in sys.modules or not hasattr(sys.modules["mlflow"], "set_tracking_uri"):
        mlflow_stub = types.ModuleType("mlflow")
        mlflow_stub.set_tracking_uri = MagicMock()
        mlflow_stub.set_experiment = MagicMock()
        mlflow_stub.start_run = MagicMock()
        mlflow_stub.log_param = MagicMock()
        mlflow_stub.log_metrics = MagicMock()
        mlflow_stub.register_model = MagicMock()
        mlflow_stub.ActiveRun = MagicMock()
        sys.modules["mlflow"] = mlflow_stub

    if "mlflow.tracking" not in sys.modules:
        tracking_stub = types.ModuleType("mlflow.tracking")
        tracking_stub.MlflowClient = MagicMock()
        sys.modules["mlflow.tracking"] = tracking_stub
        sys.modules["mlflow"].tracking = tracking_stub  # type: ignore[attr-defined]


_ensure_mlflow_stubs()

import src.pipeline.tracking as tracking_module  # noqa: E402
from src.pipeline.tracking import log_epoch, start_run  # noqa: E402
from src.config import settings  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _reset_mlflow_mocks() -> None:
    """Reset all mlflow stub call counts between tests."""
    mlflow = sys.modules["mlflow"]
    mlflow.set_tracking_uri.reset_mock()
    mlflow.set_experiment.reset_mock()
    mlflow.start_run.reset_mock()
    mlflow.log_param.reset_mock()
    mlflow.log_metrics.reset_mock()


# ---------------------------------------------------------------------------
# start_run tests
# ---------------------------------------------------------------------------

def test_start_run_logs_model_arch() -> None:
    """Assert mlflow.log_param is called with 'model_arch' and the arch value."""
    _reset_mlflow_mocks()
    mlflow = sys.modules["mlflow"]

    arch = "efficientnetv2_s"
    with patch.object(tracking_module, "mlflow", mlflow):
        start_run(arch=arch, hyperparams={}, dvc_hash="abc123")

    mlflow.log_param.assert_any_call("model_arch", arch)


def test_start_run_logs_all_hyperparams() -> None:
    """Assert mlflow.log_param is called for each hyperparameter key-value pair."""
    _reset_mlflow_mocks()
    mlflow = sys.modules["mlflow"]

    hyperparams = {"lr": 0.001, "batch_size": 32, "epochs": 10}
    with patch.object(tracking_module, "mlflow", mlflow):
        start_run(arch="vit_base_patch16_224", hyperparams=hyperparams, dvc_hash="abc123")

    for key, value in hyperparams.items():
        mlflow.log_param.assert_any_call(key, value)


def test_start_run_logs_dvc_hash() -> None:
    """Assert mlflow.log_param is called with 'dataset_dvc_hash'."""
    _reset_mlflow_mocks()
    mlflow = sys.modules["mlflow"]

    dvc_hash = "deadbeef1234"
    with patch.object(tracking_module, "mlflow", mlflow):
        start_run(arch="vit_base_patch16_224", hyperparams={}, dvc_hash=dvc_hash)

    mlflow.log_param.assert_any_call("dataset_dvc_hash", dvc_hash)


def test_start_run_logs_timestamp() -> None:
    """Assert mlflow.log_param is called with 'training_start_timestamp'."""
    _reset_mlflow_mocks()
    mlflow = sys.modules["mlflow"]

    with patch.object(tracking_module, "mlflow", mlflow):
        start_run(arch="vit_base_patch16_224", hyperparams={}, dvc_hash="abc123")

    logged_keys = [c.args[0] for c in mlflow.log_param.call_args_list]
    assert "training_start_timestamp" in logged_keys, (
        f"'training_start_timestamp' not found in logged params: {logged_keys}"
    )


def test_start_run_sets_tracking_uri() -> None:
    """Assert mlflow.set_tracking_uri is called with settings.mlflow_tracking_uri."""
    _reset_mlflow_mocks()
    mlflow = sys.modules["mlflow"]

    with patch.object(tracking_module, "mlflow", mlflow):
        start_run(arch="vit_base_patch16_224", hyperparams={}, dvc_hash="abc123")

    mlflow.set_tracking_uri.assert_called_once_with(settings.mlflow_tracking_uri)


def test_start_run_sets_experiment() -> None:
    """Assert mlflow.set_experiment is called with settings.mlflow_experiment_name."""
    _reset_mlflow_mocks()
    mlflow = sys.modules["mlflow"]

    with patch.object(tracking_module, "mlflow", mlflow):
        start_run(arch="vit_base_patch16_224", hyperparams={}, dvc_hash="abc123")

    mlflow.set_experiment.assert_called_once_with(settings.mlflow_experiment_name)


# ---------------------------------------------------------------------------
# log_epoch tests
# ---------------------------------------------------------------------------

def test_log_epoch_logs_all_metrics() -> None:
    """Assert mlflow.log_metrics is called with all 5 metrics and the correct step."""
    _reset_mlflow_mocks()
    mlflow = sys.modules["mlflow"]

    mock_run = MagicMock()
    epoch = 3
    loss, auc, f1, precision, recall = 0.42, 0.91, 0.88, 0.87, 0.89

    with patch.object(tracking_module, "mlflow", mlflow):
        log_epoch(
            run=mock_run,
            epoch=epoch,
            loss=loss,
            auc=auc,
            f1=f1,
            precision=precision,
            recall=recall,
        )

    mlflow.log_metrics.assert_called_once_with(
        {
            "train_loss": loss,
            "auc_roc": auc,
            "f1_score": f1,
            "precision": precision,
            "recall": recall,
        },
        step=epoch,
    )
