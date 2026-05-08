"""MLflow training run tracking utilities."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

import mlflow
from mlflow.tracking import MlflowClient

from src.config import settings


def start_run(arch: str, hyperparams: dict, dvc_hash: str) -> mlflow.ActiveRun:
    """Start a new MLflow run and log initial parameters.

    Args:
        arch: Model architecture name.
        hyperparams: Dictionary of hyperparameter names to values.
        dvc_hash: DVC dataset hash for reproducibility.

    Returns:
        The active MLflow run context manager.
    """
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment_name)

    run = mlflow.start_run()

    mlflow.log_param("model_arch", arch)
    for key, value in hyperparams.items():
        mlflow.log_param(key, value)
    mlflow.log_param("dataset_dvc_hash", dvc_hash)
    mlflow.log_param(
        "training_start_timestamp",
        datetime.now(tz=timezone.utc).isoformat(),
    )

    return run


def log_epoch(
    run: mlflow.ActiveRun,
    epoch: int,
    loss: float,
    auc: float,
    f1: float,
    precision: float,
    recall: float,
) -> None:
    """Log per-epoch training metrics to MLflow.

    Args:
        run: The active MLflow run (unused directly; metrics are logged to the
             current active run, which must match).
        epoch: Current epoch number, used as the step.
        loss: Training loss for this epoch.
        auc: AUC-ROC score for this epoch.
        f1: F1 score for this epoch.
        precision: Precision for this epoch.
        recall: Recall for this epoch.
    """
    mlflow.log_metrics(
        {
            "train_loss": loss,
            "auc_roc": auc,
            "f1_score": f1,
            "precision": precision,
            "recall": recall,
        },
        step=epoch,
    )


def register_model(run_id: str, metrics: dict, version_tag: str) -> str:
    """Register a trained model artifact in the MLflow Model Registry.

    Args:
        run_id: The MLflow run ID whose artifact should be registered.
        metrics: Final evaluation metrics to store as tags on the model version.
        version_tag: A human-readable version label (e.g. "v1.2.0") to tag the version.

    Returns:
        The registered model version number as a string.
    """
    model_uri = f"runs:/{run_id}/model"
    result = mlflow.register_model(model_uri=model_uri, name=settings.mlflow_model_name)

    client = MlflowClient(tracking_uri=settings.mlflow_tracking_uri)
    version = result.version

    client.set_model_version_tag(
        name=settings.mlflow_model_name,
        version=version,
        key="version_tag",
        value=version_tag,
    )

    for metric_key, metric_value in metrics.items():
        client.set_model_version_tag(
            name=settings.mlflow_model_name,
            version=version,
            key=f"metric.{metric_key}",
            value=str(metric_value),
        )

    return str(version)


def promote_model(version: str, stage: Literal["Staging", "Production", "Archived"]) -> None:
    """Transition a registered model version to the given lifecycle stage.

    When promoting to "Production", the current Production version(s) are
    automatically archived first.

    Args:
        version: The model version number to promote.
        stage: Target stage — one of "Staging", "Production", or "Archived".
    """
    client = MlflowClient(tracking_uri=settings.mlflow_tracking_uri)
    model_name = settings.mlflow_model_name

    if stage == "Production":
        current_production = client.get_latest_versions(model_name, stages=["Production"])
        for prod_version in current_production:
            if prod_version.version != version:
                client.transition_model_version_stage(
                    name=model_name,
                    version=prod_version.version,
                    stage="Archived",
                )

    client.transition_model_version_stage(
        name=model_name,
        version=version,
        stage=stage,
    )
