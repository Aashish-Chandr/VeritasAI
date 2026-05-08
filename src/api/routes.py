"""FastAPI router for the deepfake detection API."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import logging
import time
from typing import Optional

import httpx
from fastapi import APIRouter, BackgroundTasks, Header, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from prometheus_client import Counter, Histogram
from pydantic import BaseModel

from src.config import settings
from src.deployment.loop import loop_state_manager
from src.model.engine import DetectionEngine
from src.models import DetectionResult, LoopState, MediaInput
from src.monitoring.drift import DriftMonitor

try:
    import redis as redis_lib
    _redis_available = True
except ImportError:
    _redis_available = False

logger = logging.getLogger(__name__)

router = APIRouter()

# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------

class RetrainRequest(BaseModel):
    alert_id: str
    metric_name: str
    observed: float


# ---------------------------------------------------------------------------
# Redis helper
# ---------------------------------------------------------------------------

_redis_client: Optional[object] = None


def _get_redis():
    """Return a Redis client, or None if redis is unavailable / not configured."""
    global _redis_client
    if not _redis_available:
        return None
    if _redis_client is None:
        try:
            _redis_client = redis_lib.from_url(settings.redis_url)
        except Exception:
            logger.warning("Could not connect to Redis at %s", settings.redis_url)
            return None
    return _redis_client

# Prometheus metrics
REQUESTS_TOTAL = Counter(
    "deepfake_requests_total",
    "Total number of detection requests",
    ["status"],
)
REQUEST_DURATION = Histogram(
    "deepfake_request_duration_seconds",
    "Request duration in seconds",
    buckets=[0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0],
)
CONFIDENCE_SCORE = Histogram(
    "deepfake_confidence_score",
    "Confidence score distribution",
    buckets=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
)

# Shared engine instance (loaded once at import time).
_engine = DetectionEngine()

# Drift monitor singleton — scores are pushed after each successful detection.
_drift_monitor = DriftMonitor()


@router.get("/health")
async def health() -> JSONResponse:
    """Return service health and current loop state."""
    return JSONResponse(
        status_code=200,
        content={"status": "ok", "loop_state": loop_state_manager.get_state().model_dump(mode="json")},
    )


@router.post("/detect", response_model=DetectionResult)
async def detect(file: UploadFile, background_tasks: BackgroundTasks) -> DetectionResult:
    """Accept a media file and return a deepfake detection result.

    - HTTP 413 if the file exceeds ``Settings.max_file_bytes``.
    - HTTP 500 for any unhandled engine error.
    """
    content = await file.read()

    if len(content) > settings.max_file_bytes:
        REQUESTS_TOTAL.labels(status="rejected").inc()
        raise HTTPException(status_code=413, detail="File too large")

    media_input = MediaInput(
        filename=file.filename or "upload",
        content_type=file.content_type or "application/octet-stream",
        data=content,
    )

    loop = asyncio.get_event_loop()
    start_time = time.monotonic()
    try:
        result: DetectionResult = await loop.run_in_executor(
            None, _engine.predict, media_input
        )
    except Exception:
        logger.exception("Unhandled error in DetectionEngine.predict")
        REQUESTS_TOTAL.labels(status="error").inc()
        raise HTTPException(status_code=500, detail="Internal server error")

    REQUEST_DURATION.observe(time.monotonic() - start_time)
    REQUESTS_TOTAL.labels(status="success").inc()
    CONFIDENCE_SCORE.observe(result.confidence_score)

    background_tasks.add_task(_drift_monitor.add_score, result.confidence_score)

    return result


# ---------------------------------------------------------------------------
# Retraining webhook
# ---------------------------------------------------------------------------

_RETRAIN_TTL_SECONDS = 7 * 24 * 3600  # 7 days


def _validate_hmac(body: bytes, signature_header: str) -> bool:
    """Return True if the HMAC-SHA256 signature matches the request body."""
    secret = settings.retrain_webhook_secret
    if not secret:
        # No secret configured — skip validation (dev/test mode).
        return True
    expected = hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, signature_header)


@router.post("/retrain", status_code=202)
async def retrain_webhook(
    request: Request,
    x_webhook_signature: Optional[str] = Header(default=None, alias="X-Webhook-Signature"),
) -> JSONResponse:
    """Receive a drift alert and enqueue a retraining DAG run.

    - Validates HMAC-SHA256 signature from ``X-Webhook-Signature``.
    - Deduplicates via Redis using ``retrain:seen:{alert_id}`` with a 7-day TTL.
    - Triggers an Airflow DAG run (or logs a placeholder when Airflow is not configured).
    """
    body = await request.body()

    # --- HMAC validation ---
    sig = x_webhook_signature or ""
    if not _validate_hmac(body, sig):
        raise HTTPException(status_code=401, detail="Invalid webhook signature")

    # --- Parse payload ---
    try:
        payload = RetrainRequest.model_validate_json(body)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    alert_id = payload.alert_id
    redis_key = f"retrain:seen:{alert_id}"

    # --- Idempotency check ---
    r = _get_redis()
    if r is not None:
        try:
            if r.exists(redis_key):
                return JSONResponse(
                    status_code=200,
                    content={"status": "already_processed", "alert_id": alert_id},
                )
            r.setex(redis_key, _RETRAIN_TTL_SECONDS, "1")
        except Exception:
            logger.warning("Redis operation failed for key %s; proceeding without idempotency guard", redis_key)
    else:
        logger.warning("Redis unavailable; idempotency check skipped for alert_id=%s", alert_id)

    # --- Trigger Airflow DAG run ---
    airflow_url = getattr(settings, "airflow_url", None)
    if airflow_url:
        dag_id = getattr(settings, "retrain_dag_id", "deepfake_retrain")
        trigger_url = f"{airflow_url.rstrip('/')}/api/v1/dags/{dag_id}/dagRuns"
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                resp = await client.post(
                    trigger_url,
                    json={"conf": {"alert_id": alert_id}},
                    headers={"Content-Type": "application/json"},
                )
                resp.raise_for_status()
                logger.info("Airflow DAG run triggered for alert_id=%s", alert_id)
        except Exception:
            logger.exception("Failed to trigger Airflow DAG run for alert_id=%s", alert_id)
    else:
        logger.info(
            "[placeholder] Airflow not configured — would trigger retraining DAG with alert_id=%s",
            alert_id,
        )

    return JSONResponse(
        status_code=202,
        content={"status": "accepted", "alert_id": alert_id},
    )
