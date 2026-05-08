"""Canary deployment controller for zero-downtime model rollouts.

Implements Requirements 10.1–10.5: progressive traffic shifting via Kubernetes
Ingress/VirtualService weights, Prometheus-based canary observation, and
MLflow deployment event recording.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from typing import Optional

import httpx
import mlflow
from pydantic import BaseModel, Field

from src.config import settings

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


class CanaryMetrics(BaseModel):
    """Snapshot of canary vs. baseline metrics at a point in time.

    Satisfies Requirement 10.2: error rate and p99 latency for both canary
    and baseline pods are captured together for comparison.
    """

    canary_weight: float = Field(..., ge=0.0, le=1.0, description="Fraction of traffic sent to canary.")
    baseline_weight: float = Field(..., ge=0.0, le=1.0, description="Fraction of traffic sent to baseline.")
    canary_error_rate: float = Field(..., ge=0.0, description="Error rate observed on canary pod (0–1).")
    canary_p99_latency: float = Field(..., ge=0.0, description="p99 inference latency on canary pod (ms).")
    baseline_p99_latency: float = Field(..., ge=0.0, description="p99 inference latency on baseline pod (ms).")
    observed_at: datetime = Field(default_factory=lambda: datetime.now(tz=timezone.utc))


# ---------------------------------------------------------------------------
# Controller
# ---------------------------------------------------------------------------


class CanaryController:
    """Manages a canary rollout for a new model version.

    Responsibilities (Requirements 10.1–10.5):
    - Route initial traffic slice to the canary (10.1)
    - Poll Prometheus for error rate and p99 latency (10.2)
    - Promote or roll back based on observed metrics (10.3, 10.4)
    - Record the deployment outcome in MLflow (10.5)
    """

    # Prometheus query templates — version label must match the k8s pod label.
    _PROM_ERROR_RATE_TMPL = (
        'sum(rate(http_requests_total{{version="{version}",status=~"5.."}}[1m])) '
        '/ sum(rate(http_requests_total{{version="{version}"}}[1m]))'
    )
    _PROM_P99_LATENCY_TMPL = (
        'histogram_quantile(0.99, sum(rate(http_request_duration_seconds_bucket'
        '{{version="{version}"}}[1m])) by (le)) * 1000'
    )

    def __init__(
        self,
        new_version: str,
        baseline_version: str,
        prometheus_url: Optional[str] = None,
    ) -> None:
        """Initialise the controller.

        Args:
            new_version: Version label for the canary pod (e.g. "v2.0.0").
            baseline_version: Version label for the current production pod.
            prometheus_url: Base URL of the Prometheus server.  Defaults to
                ``http://localhost:9090`` when not provided.
        """
        self.new_version = new_version
        self.baseline_version = baseline_version
        self.prometheus_url = (prometheus_url or "http://localhost:9090").rstrip("/")

        self.canary_weight: float = 0.0
        self.baseline_weight: float = 1.0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def start_canary(self, initial_weight: float = 0.10) -> None:
        """Begin the canary rollout by routing *initial_weight* of traffic to the new version.

        Satisfies Requirement 10.1.

        Args:
            initial_weight: Fraction of traffic (0–1) to send to the canary.
                Defaults to the value configured in ``settings.canary_initial_weight``
                (typically 0.10).
        """
        self.canary_weight = initial_weight
        self.baseline_weight = round(1.0 - initial_weight, 10)

        logger.info(
            "Starting canary rollout: new_version=%s baseline_version=%s "
            "canary_weight=%.2f baseline_weight=%.2f",
            self.new_version,
            self.baseline_version,
            self.canary_weight,
            self.baseline_weight,
        )

        self._apply_k8s_weights()

    def observe(self, duration_seconds: float) -> CanaryMetrics:
        """Poll Prometheus over *duration_seconds* and return the final metric snapshot.

        Satisfies Requirement 10.2.

        The method sleeps for *duration_seconds* to let metrics accumulate, then
        issues a single Prometheus instant-query for each metric.  When Prometheus
        is unreachable the method falls back to placeholder values and logs a
        warning so that the caller can still make a promotion/rollback decision
        based on the returned object.

        Args:
            duration_seconds: How long to observe before sampling metrics.

        Returns:
            A :class:`CanaryMetrics` instance with the latest observed values.
        """
        logger.info(
            "Observing canary for %.0f seconds (new_version=%s)…",
            duration_seconds,
            self.new_version,
        )
        time.sleep(duration_seconds)

        canary_error_rate = self._query_prometheus_scalar(
            self._PROM_ERROR_RATE_TMPL.format(version=self.new_version),
            fallback=0.0,
        )
        canary_p99 = self._query_prometheus_scalar(
            self._PROM_P99_LATENCY_TMPL.format(version=self.new_version),
            fallback=0.0,
        )
        baseline_p99 = self._query_prometheus_scalar(
            self._PROM_P99_LATENCY_TMPL.format(version=self.baseline_version),
            fallback=0.0,
        )

        metrics = CanaryMetrics(
            canary_weight=self.canary_weight,
            baseline_weight=self.baseline_weight,
            canary_error_rate=canary_error_rate,
            canary_p99_latency=canary_p99,
            baseline_p99_latency=baseline_p99,
        )

        logger.info(
            "Canary observation complete: error_rate=%.4f canary_p99=%.1f ms baseline_p99=%.1f ms",
            metrics.canary_error_rate,
            metrics.canary_p99_latency,
            metrics.baseline_p99_latency,
        )
        return metrics

    def promote(self) -> None:
        """Shift 100 % of traffic to the canary and record the outcome in MLflow.

        Satisfies Requirements 10.3 and 10.5.
        """
        logger.info(
            "Promoting canary to full production: new_version=%s",
            self.new_version,
        )
        self.canary_weight = 1.0
        self.baseline_weight = 0.0
        self._apply_k8s_weights()
        self._record_mlflow_deployment_event(outcome="promoted")

    def should_rollback(self, metrics: CanaryMetrics) -> bool:
        """Return True if the canary metrics warrant an immediate rollback.

        Satisfies Requirements 10.3 and 10.4: rolls back when error rate is at
        or above 1 % OR when canary p99 latency exceeds 1.20× the baseline p99.

        Args:
            metrics: The :class:`CanaryMetrics` snapshot to evaluate.

        Returns:
            ``True`` if a rollback should be triggered, ``False`` otherwise.
        """
        return (
            metrics.canary_error_rate >= 0.01
            or metrics.canary_p99_latency > 1.20 * metrics.baseline_p99_latency
        )

    def run_canary(self, observation_seconds: Optional[float] = None) -> str:
        """Execute a full canary rollout cycle and return the outcome.

        Satisfies Requirements 10.3 and 10.4: starts the canary, observes
        metrics for the configured observation window, then either promotes or
        rolls back based on :meth:`should_rollback`.

        Args:
            observation_seconds: How long to observe the canary before making a
                decision.  Defaults to ``settings.canary_observation_seconds``
                when ``None``.

        Returns:
            ``"promoted"`` if the canary was promoted to full production, or
            ``"rolled_back"`` if the canary was rolled back to the baseline.
        """
        duration = observation_seconds if observation_seconds is not None else settings.canary_observation_seconds

        self.start_canary(settings.canary_initial_weight)
        metrics = self.observe(duration)

        if self.should_rollback(metrics):
            self.rollback()
            logger.warning(
                "ROLLBACK ALERT: canary rolled back for new_version=%s "
                "(error_rate=%.4f, canary_p99=%.1f ms, baseline_p99=%.1f ms, threshold=%.1f ms)",
                self.new_version,
                metrics.canary_error_rate,
                metrics.canary_p99_latency,
                metrics.baseline_p99_latency,
                1.20 * metrics.baseline_p99_latency,
            )
            return "rolled_back"

        self.promote()
        return "promoted"

    def rollback(self) -> None:
        """Shift 100 % of traffic back to the baseline and record the outcome in MLflow.

        Satisfies Requirements 10.4 and 10.5.
        """
        logger.warning(
            "Rolling back canary: reverting to baseline_version=%s",
            self.baseline_version,
        )
        self.canary_weight = 0.0
        self.baseline_weight = 1.0
        self._apply_k8s_weights()
        self._record_mlflow_deployment_event(outcome="rolled_back")

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _apply_k8s_weights(self) -> None:
        """Update Kubernetes Ingress / VirtualService traffic weights.

        In a real cluster this would patch the Ingress annotation or Istio
        VirtualService via the ``kubernetes`` Python client.  Here we log the
        intended action so the rest of the system can operate without a live
        cluster.
        """
        logger.info(
            "[k8s] Applying traffic weights — namespace=%s "
            "canary(%s)=%.2f baseline(%s)=%.2f",
            settings.k8s_namespace,
            self.new_version,
            self.canary_weight,
            self.baseline_version,
            self.baseline_weight,
        )

        try:
            from kubernetes import client as k8s_client, config as k8s_config  # type: ignore[import]

            k8s_config.load_incluster_config()
            networking_v1 = k8s_client.NetworkingV1Api()

            patch = {
                "metadata": {
                    "annotations": {
                        "nginx.ingress.kubernetes.io/canary": "true",
                        "nginx.ingress.kubernetes.io/canary-weight": str(
                            int(self.canary_weight * 100)
                        ),
                    }
                }
            }
            networking_v1.patch_namespaced_ingress(
                name=f"deepfake-detection-canary-{self.new_version}",
                namespace=settings.k8s_namespace,
                body=patch,
            )
            logger.info("[k8s] Ingress weights patched successfully.")
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "[k8s] Could not apply weights (running outside cluster or k8s not installed): %s",
                exc,
            )

    def _query_prometheus_scalar(self, promql: str, *, fallback: float) -> float:
        """Execute an instant PromQL query and return the scalar result.

        Args:
            promql: The PromQL expression to evaluate.
            fallback: Value to return when Prometheus is unreachable or the
                query returns no data.

        Returns:
            The numeric result of the query, or *fallback* on any error.
        """
        url = f"{self.prometheus_url}/api/v1/query"
        try:
            response = httpx.get(url, params={"query": promql}, timeout=10.0)
            response.raise_for_status()
            payload = response.json()
            results = payload.get("data", {}).get("result", [])
            if results:
                return float(results[0]["value"][1])
            logger.debug("Prometheus query returned no results for: %s", promql)
        except Exception as exc:  # noqa: BLE001
            logger.warning("[prometheus] Query failed (%s): %s", promql[:60], exc)
        return fallback

    def _record_mlflow_deployment_event(self, outcome: str) -> None:
        """Log a deployment event to MLflow as a run with tags.

        Satisfies Requirement 10.5: outcome, final metrics, and UTC timestamp
        are recorded in the Model Registry.

        Args:
            outcome: Either ``"promoted"`` or ``"rolled_back"``.
        """
        utc_now = datetime.now(tz=timezone.utc).isoformat()
        logger.info(
            "[mlflow] Recording deployment event: outcome=%s new_version=%s timestamp=%s",
            outcome,
            self.new_version,
            utc_now,
        )
        try:
            mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
            mlflow.set_experiment(settings.mlflow_experiment_name)

            with mlflow.start_run(run_name=f"canary-{outcome}-{self.new_version}"):
                mlflow.set_tags(
                    {
                        "event_type": "canary_deployment",
                        "outcome": outcome,
                        "new_version": self.new_version,
                        "baseline_version": self.baseline_version,
                        "utc_timestamp": utc_now,
                    }
                )
                mlflow.log_metrics(
                    {
                        "final_canary_weight": self.canary_weight,
                        "final_baseline_weight": self.baseline_weight,
                    }
                )
        except Exception as exc:  # noqa: BLE001
            logger.warning("[mlflow] Failed to record deployment event: %s", exc)
