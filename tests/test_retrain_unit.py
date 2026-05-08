"""Unit tests for the promote_or_reject DAG task callable.

Tests verify the AUC-ROC quality gate logic:
- AUC-ROC >= 0.90 → register + promote to Staging
- AUC-ROC < 0.90  → AirflowException raised, promote_model NOT called

Airflow and MLflow are stubbed via sys.modules so no real Airflow/MLflow
installation is required.
"""

from __future__ import annotations

import sys
import types
from unittest.mock import MagicMock, patch

import pytest

# ---------------------------------------------------------------------------
# Stub Airflow before importing the DAG module
# ---------------------------------------------------------------------------

def _make_stub(name: str) -> types.ModuleType:
    mod = types.ModuleType(name)
    mod.__spec__ = None  # type: ignore[attr-defined]
    return mod


# airflow.exceptions.AirflowException — we need the real class so raise/catch works
class _AirflowException(Exception):
    pass


_airflow = _make_stub("airflow")
_airflow_exceptions = _make_stub("airflow.exceptions")
_airflow_exceptions.AirflowException = _AirflowException  # type: ignore[attr-defined]
_airflow.exceptions = _airflow_exceptions  # type: ignore[attr-defined]

_airflow_operators = _make_stub("airflow.operators")
_airflow_operators_python = _make_stub("airflow.operators.python")
_airflow_operators_python.PythonOperator = MagicMock()  # type: ignore[attr-defined]
_airflow_operators.python = _airflow_operators_python  # type: ignore[attr-defined]

# DAG context manager stub
_dag_instance = MagicMock()
_dag_instance.__enter__ = MagicMock(return_value=_dag_instance)
_dag_instance.__exit__ = MagicMock(return_value=False)
_airflow.DAG = MagicMock(return_value=_dag_instance)  # type: ignore[attr-defined]

sys.modules.setdefault("airflow", _airflow)
sys.modules.setdefault("airflow.exceptions", _airflow_exceptions)
sys.modules.setdefault("airflow.operators", _airflow_operators)
sys.modules.setdefault("airflow.operators.python", _airflow_operators_python)

# ---------------------------------------------------------------------------
# Stub MLflow so src.pipeline.tracking imports cleanly
# ---------------------------------------------------------------------------

_mlflow = _make_stub("mlflow")
_mlflow.set_tracking_uri = MagicMock()  # type: ignore[attr-defined]
_mlflow.set_experiment = MagicMock()  # type: ignore[attr-defined]
_mlflow.start_run = MagicMock()  # type: ignore[attr-defined]
_mlflow.end_run = MagicMock()  # type: ignore[attr-defined]
_mlflow.log_param = MagicMock()  # type: ignore[attr-defined]
_mlflow.log_metrics = MagicMock()  # type: ignore[attr-defined]
_mlflow.register_model = MagicMock()  # type: ignore[attr-defined]
_mlflow.ActiveRun = MagicMock  # type: ignore[attr-defined]

_mlflow_tracking = _make_stub("mlflow.tracking")
_mlflow_tracking.MlflowClient = MagicMock()  # type: ignore[attr-defined]
_mlflow.tracking = _mlflow_tracking  # type: ignore[attr-defined]

sys.modules.setdefault("mlflow", _mlflow)
sys.modules.setdefault("mlflow.tracking", _mlflow_tracking)

# Also stub airflow.dags so the package hierarchy resolves
_airflow_dags = _make_stub("airflow.dags")
_airflow.dags = _airflow_dags  # type: ignore[attr-defined]
sys.modules.setdefault("airflow.dags", _airflow_dags)

# ---------------------------------------------------------------------------
# Now import the callable under test via importlib (file path import)
# ---------------------------------------------------------------------------

import importlib.util  # noqa: E402
import pathlib  # noqa: E402

_dag_path = pathlib.Path(__file__).parent.parent / "airflow" / "dags" / "retrain_dag.py"
_spec = importlib.util.spec_from_file_location("retrain_dag", _dag_path)
_retrain_dag_module = importlib.util.module_from_spec(_spec)  # type: ignore[arg-type]
sys.modules["retrain_dag"] = _retrain_dag_module
_spec.loader.exec_module(_retrain_dag_module)  # type: ignore[union-attr]

promote_or_reject = _retrain_dag_module.promote_or_reject  # type: ignore[attr-defined]

# The real AirflowException used inside the DAG module
from airflow.exceptions import AirflowException  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_ti(auc_roc: float, run_id: str = "run-abc123") -> MagicMock:
    """Build a minimal TaskInstance mock that returns the given XCom values."""
    ti = MagicMock()

    def _xcom_pull(task_ids: str, key: str):
        if task_ids == "evaluate_model" and key == "auc_roc":
            return auc_roc
        if task_ids == "train_model" and key == "run_id":
            return run_id
        return None

    ti.xcom_pull.side_effect = _xcom_pull
    return ti


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestPromoteOrRejectPromotion:
    """Tests for the happy-path: AUC-ROC meets or exceeds the threshold."""

    def test_promote_or_reject_promotes_when_auc_meets_threshold(self):
        """auc_roc=0.90 → register_model called, promote_model called with stage='Staging'."""
        ti = _make_ti(auc_roc=0.90)

        with patch("src.pipeline.tracking.promote_model") as mock_promote, \
             patch("src.pipeline.tracking.register_model", return_value="7") as mock_register:
            promote_or_reject(ti=ti)

        mock_register.assert_called_once()
        mock_promote.assert_called_once()
        _, kwargs = mock_promote.call_args
        assert kwargs.get("stage") == "Staging", (
            f"Expected stage='Staging', got {kwargs.get('stage')!r}"
        )

    def test_promote_or_reject_boundary_exactly_090(self):
        """auc_roc exactly 0.90 (at threshold) → promotion happens."""
        ti = _make_ti(auc_roc=0.90)

        with patch("src.pipeline.tracking.promote_model") as mock_promote, \
             patch("src.pipeline.tracking.register_model", return_value="3"):
            promote_or_reject(ti=ti)

        mock_promote.assert_called_once()


class TestPromoteOrRejectRejection:
    """Tests for the rejection path: AUC-ROC below threshold."""

    def test_promote_or_reject_rejects_when_auc_below_threshold(self):
        """auc_roc=0.89 → AirflowException is raised."""
        ti = _make_ti(auc_roc=0.89)

        with patch("src.pipeline.tracking.promote_model"), \
             patch("src.pipeline.tracking.register_model"):
            with pytest.raises(AirflowException):
                promote_or_reject(ti=ti)

    def test_promote_or_reject_rejects_does_not_call_promote(self):
        """auc_roc=0.89 → promote_model is NOT called."""
        ti = _make_ti(auc_roc=0.89)

        with patch("src.pipeline.tracking.promote_model") as mock_promote, \
             patch("src.pipeline.tracking.register_model"):
            with pytest.raises(AirflowException):
                promote_or_reject(ti=ti)

        mock_promote.assert_not_called()

    def test_promote_or_reject_boundary_just_below_090(self):
        """auc_roc=0.8999 (just below threshold) → rejection."""
        ti = _make_ti(auc_roc=0.8999)

        with patch("src.pipeline.tracking.promote_model") as mock_promote, \
             patch("src.pipeline.tracking.register_model"):
            with pytest.raises(AirflowException):
                promote_or_reject(ti=ti)

        mock_promote.assert_not_called()
