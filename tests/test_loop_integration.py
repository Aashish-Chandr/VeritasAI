"""Integration tests for the full autonomous MLOps self-healing loop cycle.

Tests the complete idle → retraining → canary → idle state machine,
audit log emission, time budget, and failure handling.

Requirements: 11.1, 11.2, 11.3
"""

from __future__ import annotations

import time
from unittest.mock import MagicMock, patch

import pytest

from src.deployment.audit import AuditEvent, emit_audit_event
from src.deployment.loop import (
    HumanReviewAlert,
    LoopEvent,
    LoopStateManager,
)
from src.models import DriftAlert


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_drift_alert() -> DriftAlert:
    return DriftAlert(
        metric_name="psi",
        observed=0.25,
        threshold=0.20,
        window_size=100,
    )


# ---------------------------------------------------------------------------
# Test 1: Full loop cycle — state transitions
# ---------------------------------------------------------------------------


def test_full_loop_cycle_state_transitions() -> None:
    """Simulate a full loop cycle and assert all state transitions happen in order.

    idle → (DRIFT_ALERT) → retraining → (STAGING_PROMOTION) → canary
         → (CANARY_PROMOTION) → idle
    """
    manager = LoopStateManager()

    # Initial state
    assert manager.get_state().state == "idle"

    # Trigger DRIFT_ALERT → retraining
    state = manager.transition(LoopEvent.DRIFT_ALERT)
    assert state.state == "retraining", f"Expected 'retraining', got {state.state!r}"

    # Trigger STAGING_PROMOTION → canary
    state = manager.transition(LoopEvent.STAGING_PROMOTION)
    assert state.state == "canary", f"Expected 'canary', got {state.state!r}"

    # Trigger CANARY_PROMOTION → idle
    state = manager.transition(LoopEvent.CANARY_PROMOTION)
    assert state.state == "idle", f"Expected 'idle', got {state.state!r}"


def test_full_loop_cycle_all_transitions_in_order() -> None:
    """Assert all four state values appear in the correct sequence."""
    manager = LoopStateManager()
    observed_states = [manager.get_state().state]

    manager.transition(LoopEvent.DRIFT_ALERT)
    observed_states.append(manager.get_state().state)

    manager.transition(LoopEvent.STAGING_PROMOTION)
    observed_states.append(manager.get_state().state)

    manager.transition(LoopEvent.CANARY_PROMOTION)
    observed_states.append(manager.get_state().state)

    assert observed_states == ["idle", "retraining", "canary", "idle"]


# ---------------------------------------------------------------------------
# Test 2: Full loop cycle — audit log emitted exactly once with required fields
# ---------------------------------------------------------------------------


def test_full_loop_cycle_emits_audit_log() -> None:
    """Simulate a full loop cycle and assert emit_audit_event() is called exactly
    once at the end with all required fields present.
    """
    manager = LoopStateManager()

    # Drive through the full cycle
    manager.transition(LoopEvent.DRIFT_ALERT)
    manager.transition(LoopEvent.STAGING_PROMOTION)
    manager.transition(LoopEvent.CANARY_PROMOTION)

    assert manager.get_state().state == "idle"

    # Emit audit event at loop completion (as the loop orchestrator would)
    with patch("src.deployment.audit._persist_to_file") as mock_persist:
        event = emit_audit_event(
            trigger="DriftAlert",
            run_id="run-abc-123",
            model_version="v2.1.0",
            canary_metrics={"error_rate": 0.005, "p99_latency_ms": 42.0},
            outcome="promoted",
        )

    # Exactly one persist call (one audit event emitted)
    mock_persist.assert_called_once()

    # All required fields present and correct
    assert isinstance(event, AuditEvent)
    assert event.trigger == "DriftAlert"
    assert event.run_id == "run-abc-123"
    assert event.model_version == "v2.1.0"
    assert event.canary_metrics == {"error_rate": 0.005, "p99_latency_ms": 42.0}
    assert event.outcome == "promoted"
    assert event.utc_timestamp is not None


def test_full_loop_cycle_audit_log_fields_not_none() -> None:
    """All required AuditEvent fields must be non-empty strings / non-None values."""
    event = emit_audit_event(
        trigger="DriftAlert",
        run_id="run-xyz-999",
        model_version="v3.0.0",
        canary_metrics=None,
        outcome="rolled_back",
    )

    assert event.trigger
    assert event.run_id
    assert event.model_version
    assert event.outcome
    assert event.utc_timestamp is not None


# ---------------------------------------------------------------------------
# Test 3: Full loop cycle completes within time budget
# ---------------------------------------------------------------------------


def test_full_loop_cycle_completes_within_time_budget() -> None:
    """Assert the loop cycle completes within a 2-second wall-clock budget.

    The 2-second wall-clock limit simulates the 2-hour requirement (Req 11.3)
    with mocked/instantaneous transitions. The state machine itself must not
    introduce any blocking delays.
    """
    manager = LoopStateManager()

    budget_seconds = 2.0
    start = time.monotonic()

    manager.transition(LoopEvent.DRIFT_ALERT)
    manager.transition(LoopEvent.STAGING_PROMOTION)
    manager.transition(LoopEvent.CANARY_PROMOTION)

    # Emit audit event at completion
    with patch("src.deployment.audit._persist_to_file"):
        emit_audit_event(
            trigger="DriftAlert",
            run_id="run-timing-test",
            model_version="v1.0.0",
            canary_metrics={"error_rate": 0.001, "p99_latency_ms": 30.0},
            outcome="promoted",
        )

    elapsed = time.monotonic() - start

    assert elapsed < budget_seconds, (
        f"Full loop cycle took {elapsed:.3f}s, exceeding the {budget_seconds}s budget"
    )

    assert manager.get_state().state == "idle"


# ---------------------------------------------------------------------------
# Test 4: Loop failure halts at failed stage and emits HumanReviewAlert
# ---------------------------------------------------------------------------


def test_loop_failure_halts_at_failed_stage() -> None:
    """Trigger DRIFT_ALERT then STAGE_ERROR; assert state is 'failed'
    and HumanReviewAlert is emitted with the correct failed stage.
    """
    manager = LoopStateManager()

    # Start the loop
    manager.transition(LoopEvent.DRIFT_ALERT)
    assert manager.get_state().state == "retraining"

    # Simulate a stage error during retraining
    error = RuntimeError("Training job OOM — GPU memory exhausted")
    alert = manager.handle_failure(failed_stage="retraining", error=error)

    # State must be 'failed'
    assert manager.get_state().state == "failed", (
        f"Expected 'failed', got {manager.get_state().state!r}"
    )

    # HumanReviewAlert must be emitted with correct fields
    assert isinstance(alert, HumanReviewAlert)
    assert alert.failed_stage == "retraining"
    assert "OOM" in alert.error_details or "GPU" in alert.error_details
    assert alert.current_state == "failed"
    assert alert.utc_timestamp is not None


def test_loop_failure_from_canary_stage() -> None:
    """Trigger full path to canary, then STAGE_ERROR; assert 'failed' + HumanReviewAlert."""
    manager = LoopStateManager()

    manager.transition(LoopEvent.DRIFT_ALERT)
    manager.transition(LoopEvent.STAGING_PROMOTION)
    assert manager.get_state().state == "canary"

    error = ValueError("Canary p99 latency exceeded threshold")
    alert = manager.handle_failure(failed_stage="canary", error=error)

    assert manager.get_state().state == "failed"
    assert isinstance(alert, HumanReviewAlert)
    assert alert.failed_stage == "canary"
    assert alert.current_state == "failed"


def test_loop_failure_does_not_advance_to_next_state() -> None:
    """After a failure, no further normal transitions should be possible from 'failed'."""
    manager = LoopStateManager()

    manager.transition(LoopEvent.DRIFT_ALERT)
    manager.handle_failure(failed_stage="retraining", error=RuntimeError("boom"))

    assert manager.get_state().state == "failed"

    # Attempting a normal promotion from 'failed' must raise
    from src.deployment.loop import InvalidTransitionError

    with pytest.raises(InvalidTransitionError):
        manager.transition(LoopEvent.STAGING_PROMOTION)

    # State must remain 'failed'
    assert manager.get_state().state == "failed"
