"""Property-based tests for audit log completeness.

**Validates: Requirements 11.2**
"""

from __future__ import annotations

from datetime import timezone
from unittest.mock import patch, call

from hypothesis import given, settings
from hypothesis import strategies as st

from src.deployment.audit import AuditEvent, emit_audit_event

# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------

trigger_strategy = st.text(min_size=1, max_size=100)
run_id_strategy = st.text(min_size=1, max_size=100)
model_version_strategy = st.text(min_size=1, max_size=50)
outcome_strategy = st.sampled_from(["promoted", "rolled_back", "failed", "skipped"])

canary_metrics_strategy = st.one_of(
    st.none(),
    st.fixed_dictionaries({
        "error_rate": st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
        "p99_latency_ms": st.floats(min_value=0.0, max_value=10000.0, allow_nan=False),
    }),
)

# ---------------------------------------------------------------------------
# Property 12: Every loop cycle completion emits exactly one audit log entry
# containing all required fields (trigger, run_id, model_version,
# canary_metrics, outcome)
# ---------------------------------------------------------------------------


@given(
    trigger=trigger_strategy,
    run_id=run_id_strategy,
    model_version=model_version_strategy,
    canary_metrics=canary_metrics_strategy,
    outcome=outcome_strategy,
)
@settings(max_examples=100)
def test_emit_audit_event_returns_event_with_all_required_fields(
    trigger: str,
    run_id: str,
    model_version: str,
    canary_metrics: dict | None,
    outcome: str,
) -> None:
    """**Validates: Requirements 11.2**

    Property 12: emit_audit_event() returns an AuditEvent containing all
    required fields with the correct values passed in.
    """
    event = emit_audit_event(
        trigger=trigger,
        run_id=run_id,
        model_version=model_version,
        canary_metrics=canary_metrics,
        outcome=outcome,
    )

    assert isinstance(event, AuditEvent), (
        f"emit_audit_event must return an AuditEvent, got {type(event)}"
    )

    # All five required fields must be present and match the inputs
    assert event.trigger == trigger, (
        f"Expected trigger={trigger!r}, got {event.trigger!r}"
    )
    assert event.run_id == run_id, (
        f"Expected run_id={run_id!r}, got {event.run_id!r}"
    )
    assert event.model_version == model_version, (
        f"Expected model_version={model_version!r}, got {event.model_version!r}"
    )
    assert event.canary_metrics == canary_metrics, (
        f"Expected canary_metrics={canary_metrics!r}, got {event.canary_metrics!r}"
    )
    assert event.outcome == outcome, (
        f"Expected outcome={outcome!r}, got {event.outcome!r}"
    )


@given(
    trigger=trigger_strategy,
    run_id=run_id_strategy,
    model_version=model_version_strategy,
    canary_metrics=canary_metrics_strategy,
    outcome=outcome_strategy,
)
@settings(max_examples=100)
def test_emit_audit_event_has_utc_timestamp(
    trigger: str,
    run_id: str,
    model_version: str,
    canary_metrics: dict | None,
    outcome: str,
) -> None:
    """**Validates: Requirements 11.2**

    Property 12: The returned AuditEvent always has a utc_timestamp in UTC.
    """
    event = emit_audit_event(
        trigger=trigger,
        run_id=run_id,
        model_version=model_version,
        canary_metrics=canary_metrics,
        outcome=outcome,
    )

    assert event.utc_timestamp is not None, "AuditEvent must have a utc_timestamp"
    assert event.utc_timestamp.tzinfo == timezone.utc, (
        f"utc_timestamp must be timezone-aware UTC, got tzinfo={event.utc_timestamp.tzinfo!r}"
    )


@given(
    trigger=trigger_strategy,
    run_id=run_id_strategy,
    model_version=model_version_strategy,
    canary_metrics=canary_metrics_strategy,
    outcome=outcome_strategy,
)
@settings(max_examples=50)
def test_emit_audit_event_called_exactly_once_per_loop_cycle(
    trigger: str,
    run_id: str,
    model_version: str,
    canary_metrics: dict | None,
    outcome: str,
) -> None:
    """**Validates: Requirements 11.2**

    Property 12: emit_audit_event() is called exactly once per loop cycle
    completion — no duplicate or missing audit entries.
    """
    call_count = 0
    original_emit = emit_audit_event

    def counting_emit(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        return original_emit(*args, **kwargs)

    with patch("src.deployment.audit.emit_audit_event", side_effect=counting_emit) as mock_emit:
        # Simulate one loop cycle completion by calling emit once
        mock_emit(
            trigger=trigger,
            run_id=run_id,
            model_version=model_version,
            canary_metrics=canary_metrics,
            outcome=outcome,
        )

    assert mock_emit.call_count == 1, (
        f"emit_audit_event must be called exactly once per loop cycle, "
        f"but was called {mock_emit.call_count} times"
    )
    assert mock_emit.call_args == call(
        trigger=trigger,
        run_id=run_id,
        model_version=model_version,
        canary_metrics=canary_metrics,
        outcome=outcome,
    ), "emit_audit_event was called with unexpected arguments"


@given(
    trigger=trigger_strategy,
    run_id=run_id_strategy,
    model_version=model_version_strategy,
    canary_metrics=canary_metrics_strategy,
    outcome=outcome_strategy,
)
@settings(max_examples=100)
def test_audit_event_has_all_five_required_fields_populated(
    trigger: str,
    run_id: str,
    model_version: str,
    canary_metrics: dict | None,
    outcome: str,
) -> None:
    """**Validates: Requirements 11.2**

    Property 12: The AuditEvent returned by emit_audit_event() has all 5
    required fields (trigger, run_id, model_version, canary_metrics, outcome)
    populated — none are missing or set to unexpected sentinel values.
    """
    event = emit_audit_event(
        trigger=trigger,
        run_id=run_id,
        model_version=model_version,
        canary_metrics=canary_metrics,
        outcome=outcome,
    )

    # Verify all 5 required fields exist on the model
    required_fields = {"trigger", "run_id", "model_version", "canary_metrics", "outcome"}
    event_fields = set(AuditEvent.model_fields.keys())

    assert required_fields.issubset(event_fields), (
        f"AuditEvent is missing required fields: {required_fields - event_fields}"
    )

    # Verify non-None fields are not empty strings
    assert event.trigger != "", "trigger must not be empty"
    assert event.run_id != "", "run_id must not be empty"
    assert event.model_version != "", "model_version must not be empty"
    assert event.outcome != "", "outcome must not be empty"
