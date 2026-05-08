"""Property-based tests for loop state machine completeness.

**Validates: Requirements 11.1, 11.4**
"""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from src.deployment.loop import (
    TRANSITIONS,
    InvalidTransitionError,
    LoopEvent,
    LoopStateManager,
)

# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------

# All valid states in the loop state machine
VALID_STATES = ["idle", "retraining", "canary", "failed"]

state_strategy = st.sampled_from(VALID_STATES)
event_strategy = st.sampled_from(list(LoopEvent))

# ---------------------------------------------------------------------------
# Property 11: The loop state machine has no undefined transitions —
# every (state, event) pair maps to a defined next state or raises a typed error
# ---------------------------------------------------------------------------


@given(state=state_strategy, event=event_strategy)
@settings(max_examples=200)
def test_every_state_event_pair_has_defined_outcome(
    state: str, event: LoopEvent
) -> None:
    """**Validates: Requirements 11.1, 11.4**

    Property 11: For every (state, event) pair, calling transition() either:
    - Returns the correct next state (if the transition is defined in TRANSITIONS), or
    - Raises InvalidTransitionError specifically (not any other exception type).

    No (state, event) pair should produce an undefined or unexpected outcome.
    """
    manager = LoopStateManager()
    manager._state = state

    key = (state, event)

    if key in TRANSITIONS:
        expected_next = TRANSITIONS[key]
        result = manager.transition(event)
        assert result.state == expected_next, (
            f"Expected transition ({state!r}, {event!r}) → {expected_next!r}, "
            f"but got {result.state!r}"
        )
    else:
        with pytest.raises(InvalidTransitionError):
            manager.transition(event)


# ---------------------------------------------------------------------------
# All defined transitions produce the correct next state
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("state,event,expected_next", [
    (state, event, next_state)
    for (state, event), next_state in TRANSITIONS.items()
])
def test_all_defined_transitions_produce_correct_next_state(
    state: str, event: LoopEvent, expected_next: str
) -> None:
    """**Validates: Requirements 11.1, 11.4**

    Property 11: Every defined transition in TRANSITIONS is reachable and
    produces the correct next state.
    """
    manager = LoopStateManager()
    manager._state = state

    result = manager.transition(event)

    assert result.state == expected_next, (
        f"Transition ({state!r}, {event!r}) expected next state {expected_next!r}, "
        f"got {result.state!r}"
    )


# ---------------------------------------------------------------------------
# All invalid (state, event) pairs raise InvalidTransitionError specifically
# ---------------------------------------------------------------------------


@given(state=state_strategy, event=event_strategy)
@settings(max_examples=200)
def test_undefined_transitions_raise_invalid_transition_error(
    state: str, event: LoopEvent
) -> None:
    """**Validates: Requirements 11.1, 11.4**

    Property 11: For every (state, event) pair NOT in TRANSITIONS, calling
    transition() raises InvalidTransitionError — not a generic Exception,
    KeyError, AttributeError, or any other exception type.
    """
    key = (state, event)
    if key in TRANSITIONS:
        return  # skip defined transitions

    manager = LoopStateManager()
    manager._state = state

    try:
        manager.transition(event)
        pytest.fail(
            f"Expected InvalidTransitionError for ({state!r}, {event!r}), "
            f"but no exception was raised."
        )
    except InvalidTransitionError:
        pass  # correct — typed error raised
    except Exception as exc:
        pytest.fail(
            f"Expected InvalidTransitionError for ({state!r}, {event!r}), "
            f"but got {type(exc).__name__}: {exc}"
        )


# ---------------------------------------------------------------------------
# Exhaustive check: every (state, event) pair in the full Cartesian product
# ---------------------------------------------------------------------------


def test_exhaustive_all_state_event_pairs() -> None:
    """**Validates: Requirements 11.1, 11.4**

    Property 11 (exhaustive): Iterate over every possible (state, event) pair
    in the full Cartesian product of VALID_STATES × LoopEvent and verify that
    each pair either transitions correctly or raises InvalidTransitionError.
    """
    for state in VALID_STATES:
        for event in LoopEvent:
            manager = LoopStateManager()
            manager._state = state
            key = (state, event)

            if key in TRANSITIONS:
                expected_next = TRANSITIONS[key]
                result = manager.transition(event)
                assert result.state == expected_next, (
                    f"Transition ({state!r}, {event!r}) → expected {expected_next!r}, "
                    f"got {result.state!r}"
                )
            else:
                with pytest.raises(InvalidTransitionError):
                    manager.transition(event)


# ---------------------------------------------------------------------------
# State is unchanged after an invalid transition attempt
# ---------------------------------------------------------------------------


@given(state=state_strategy, event=event_strategy)
@settings(max_examples=200)
def test_state_unchanged_after_invalid_transition(
    state: str, event: LoopEvent
) -> None:
    """**Validates: Requirements 11.1, 11.4**

    Property 11: When an undefined (state, event) pair raises
    InvalidTransitionError, the state machine's current state must remain
    unchanged (no partial mutation).
    """
    key = (state, event)
    if key in TRANSITIONS:
        return  # only test undefined transitions

    manager = LoopStateManager()
    manager._state = state

    with pytest.raises(InvalidTransitionError):
        manager.transition(event)

    assert manager._state == state, (
        f"State should remain {state!r} after failed transition with event {event!r}, "
        f"but got {manager._state!r}"
    )
