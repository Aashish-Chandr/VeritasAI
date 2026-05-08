"""Airflow DAG for automated deepfake model retraining.

Triggered externally (e.g. via webhook or manual trigger).
Pipeline: fetch_flagged_data → train_model → evaluate_model → promote_or_reject
"""

from __future__ import annotations

import logging
import subprocess
from datetime import datetime, timezone

from airflow import DAG
from airflow.exceptions import AirflowException
from airflow.operators.python import PythonOperator

from src.config import settings

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

FLAGGED_DATA_PATH = "data/flagged"
MODEL_ARCH = settings.model_arch
AUC_THRESHOLD = settings.retrain_auc_threshold


# ---------------------------------------------------------------------------
# Task callables
# ---------------------------------------------------------------------------


def fetch_flagged_data(**context) -> None:
    """Pull the latest flagged data from S3 via DVC."""
    logger.info("Pulling flagged data from DVC remote: %s", FLAGGED_DATA_PATH)
    result = subprocess.run(
        ["dvc", "pull", FLAGGED_DATA_PATH],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise AirflowException(
            f"dvc pull failed (exit {result.returncode}):\n{result.stderr}"
        )
    logger.info("dvc pull stdout: %s", result.stdout)


def train_model(**context) -> None:
    """Run the training pipeline and log metrics to MLflow."""
    from src.pipeline.tracking import log_epoch, start_run

    logger.info("Starting MLflow training run for arch=%s", MODEL_ARCH)

    run = start_run(
        arch=MODEL_ARCH,
        hyperparams={"epochs": 1, "batch_size": 32, "lr": 1e-4},
        dvc_hash="placeholder",
    )

    # Placeholder training loop — replace with real training logic.
    for epoch in range(1):
        log_epoch(
            run=run,
            epoch=epoch,
            loss=0.5,
            auc=0.91,
            f1=0.88,
            precision=0.87,
            recall=0.89,
        )

    import mlflow
    mlflow.end_run()
    logger.info("Training complete. MLflow run_id=%s", run.info.run_id)

    # Push run_id to XCom so downstream tasks can reference it.
    context["ti"].xcom_push(key="run_id", value=run.info.run_id)


def evaluate_model(**context) -> None:
    """Compute AUC-ROC on the holdout set and push the result to XCom.

    This is a placeholder implementation. Replace with real evaluation logic
    that loads the holdout dataset and scores the trained model.
    """
    run_id = context["ti"].xcom_pull(task_ids="train_model", key="run_id")
    logger.info("Evaluating model for run_id=%s", run_id)

    # Placeholder: in production, load holdout data and compute real AUC-ROC.
    auc_roc: float = 0.91

    logger.info("Holdout AUC-ROC = %.4f", auc_roc)
    context["ti"].xcom_push(key="auc_roc", value=auc_roc)


def promote_or_reject(**context) -> None:
    """Promote the model to Staging if AUC-ROC >= threshold, else alert."""
    from src.pipeline import tracking as _tracking

    auc_roc: float = context["ti"].xcom_pull(task_ids="evaluate_model", key="auc_roc")
    run_id: str = context["ti"].xcom_pull(task_ids="train_model", key="run_id")

    logger.info(
        "promote_or_reject: AUC-ROC=%.4f threshold=%.2f run_id=%s",
        auc_roc,
        AUC_THRESHOLD,
        run_id,
    )

    if auc_roc >= AUC_THRESHOLD:
        # Register and promote to Staging.
        version = _tracking.register_model(
            run_id=run_id,
            metrics={"auc_roc": auc_roc},
            version_tag=f"retrain-{datetime.now(tz=timezone.utc).strftime('%Y%m%dT%H%M%S')}",
        )
        _tracking.promote_model(version=version, stage="Staging")
        logger.info(
            "Model version %s promoted to Staging (AUC-ROC=%.4f >= %.2f)",
            version,
            auc_roc,
            AUC_THRESHOLD,
        )
        # Push the new model version to XCom so the canary task can consume it.
        context["ti"].xcom_push(key="new_model_version", value=version)
    else:
        msg = (
            f"Model did NOT meet quality gate: AUC-ROC={auc_roc:.4f} < "
            f"threshold={AUC_THRESHOLD:.2f}. "
            "Retaining current Production model. Human review required."
        )
        logger.error(msg)
        raise AirflowException(msg)


def start_canary_rollout(**context) -> None:
    """Trigger a canary rollout for the newly promoted model version.

    Pulls the new model version from XCom (pushed by promote_or_reject) and
    starts a canary deployment via CanaryController.  Only reached when
    promote_or_reject succeeds (i.e. AUC-ROC >= threshold).

    Satisfies Requirements 10.1 and 11.1.
    """
    from src.deployment.canary import CanaryController

    new_version: str = context["ti"].xcom_pull(
        task_ids="promote_or_reject", key="new_model_version"
    )
    baseline_version: str = "production-current"

    logger.info(
        "Starting canary rollout: new_version=%s baseline_version=%s",
        new_version,
        baseline_version,
    )

    controller = CanaryController(
        new_version=new_version,
        baseline_version=baseline_version,
    )
    controller.start_canary(initial_weight=settings.canary_initial_weight)
    logger.info("Canary rollout initiated for version %s", new_version)


# ---------------------------------------------------------------------------
# DAG definition
# ---------------------------------------------------------------------------

with DAG(
    dag_id="deepfake_retrain",
    schedule=None,          # triggered externally
    start_date=datetime(2024, 1, 1, tzinfo=timezone.utc),
    catchup=False,
    tags=["deepfake", "retraining", "mlops"],
    doc_md=__doc__,
) as dag:

    t_fetch = PythonOperator(
        task_id="fetch_flagged_data",
        python_callable=fetch_flagged_data,
    )

    t_train = PythonOperator(
        task_id="train_model",
        python_callable=train_model,
    )

    t_evaluate = PythonOperator(
        task_id="evaluate_model",
        python_callable=evaluate_model,
    )

    t_promote = PythonOperator(
        task_id="promote_or_reject",
        python_callable=promote_or_reject,
    )

    t_canary = PythonOperator(
        task_id="start_canary_rollout",
        python_callable=start_canary_rollout,
    )

    t_fetch >> t_train >> t_evaluate >> t_promote >> t_canary
