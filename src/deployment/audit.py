"""Audit log emitter for deployment loop events.

Implements Requirement 11.2: every promotion or rollback decision is recorded
as a structured JSON audit event — emitted to stdout via Python logging and
optionally persisted to a local JSONL file.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from typing import Optional

from pydantic import BaseModel, Field

from src.config import settings

logger = logging.getLogger(__name__)


class AuditEvent(BaseModel):
    """Structured record of a single deployment loop outcome.

    Fields map directly to the information available at loop completion so
    that the event is self-contained and can be replayed or audited offline.
    """

    trigger: str = Field(..., description="What initiated the loop, e.g. 'DriftAlert'.")
    run_id: str = Field(..., description="Unique identifier for this deployment run.")
    model_version: str = Field(..., description="The model version that was evaluated.")
    canary_metrics: Optional[dict] = Field(
        default=None,
        description="Serialised CanaryMetrics snapshot, or None if unavailable.",
    )
    outcome: str = Field(..., description="Result of the loop, e.g. 'promoted' or 'rolled_back'.")
    utc_timestamp: datetime = Field(
        default_factory=lambda: datetime.now(tz=timezone.utc),
        description="UTC wall-clock time when the event was emitted.",
    )


def emit_audit_event(
    trigger: str,
    run_id: str,
    model_version: str,
    canary_metrics: Optional[dict],
    outcome: str,
) -> AuditEvent:
    """Create, log, and optionally persist an :class:`AuditEvent`.

    Satisfies Requirement 11.2: the event is emitted as structured JSON to
    stdout via the standard Python logging framework and appended to a local
    JSONL file when ``settings.drift_snapshot_path`` is configured.

    Args:
        trigger: Human-readable label for what triggered the deployment loop
            (e.g. ``"DriftAlert"``).
        run_id: Unique identifier for this deployment run (e.g. an MLflow
            run ID or a UUID).
        model_version: The model version string that was evaluated (e.g.
            ``"v2.1.0"``).
        canary_metrics: A plain ``dict`` representation of the
            :class:`~src.deployment.canary.CanaryMetrics` snapshot captured
            during the canary observation window, or ``None`` if no canary
            metrics were collected.
        outcome: The final result of the deployment loop — typically
            ``"promoted"`` or ``"rolled_back"``.

    Returns:
        The :class:`AuditEvent` that was created and emitted.
    """
    event = AuditEvent(
        trigger=trigger,
        run_id=run_id,
        model_version=model_version,
        canary_metrics=canary_metrics,
        outcome=outcome,
    )

    # --- stdout via Python logging (structured JSON) ---
    payload = event.model_dump(mode="json")
    logger.info("audit_event %s", json.dumps(payload))

    # --- optional persistent JSONL file ---
    _persist_to_file(payload)

    return event


def _persist_to_file(payload: dict) -> None:
    """Append *payload* as a JSON line to the audit log file.

    The file path is derived from ``settings.drift_snapshot_path`` by
    appending ``audit_log.jsonl``.  If the directory does not exist it is
    created automatically.  Any I/O error is logged as a warning so that a
    missing or read-only filesystem never prevents the caller from continuing.

    Args:
        payload: The serialised :class:`AuditEvent` dict to persist.
    """
    if not settings.drift_snapshot_path:
        return

    audit_path = os.path.join(settings.drift_snapshot_path, "audit_log.jsonl")

    try:
        os.makedirs(settings.drift_snapshot_path, exist_ok=True)
        with open(audit_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload) + "\n")
        logger.debug("Audit event persisted to %s", audit_path)
    except OSError as exc:
        logger.warning("Could not persist audit event to %s: %s", audit_path, exc)
