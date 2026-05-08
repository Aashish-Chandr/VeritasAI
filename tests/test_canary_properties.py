"""Property-based tests for canary traffic weight invariant.

**Validates: Requirements 10.1, 10.3**
"""

from __future__ import annotations

import math

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from src.deployment.canary import CanaryController


# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------

weight_strategy = st.floats(
    min_value=0.0,
    max_value=1.0,
    allow_nan=False,
    allow_infinity=False,
)


# ---------------------------------------------------------------------------
# Property 9: canary_weight + baseline_weight == 1.0 at all times
# ---------------------------------------------------------------------------


@given(initial_weight=weight_strategy)
@settings(max_examples=500)
def test_weights_sum_to_one_after_start_canary(initial_weight: float) -> None:
    """**Validates: Requirements 10.1, 10.3**

    Property 9: After start_canary(initial_weight), canary_weight + baseline_weight == 1.0
    for any initial_weight in [0, 1].
    """
    controller = CanaryController(new_version="v2.0.0", baseline_version="v1.0.0")
    controller.start_canary(initial_weight)

    total = controller.canary_weight + controller.baseline_weight
    assert math.isclose(total, 1.0, abs_tol=1e-9), (
        f"Expected canary_weight + baseline_weight == 1.0, "
        f"got {controller.canary_weight} + {controller.baseline_weight} = {total} "
        f"(initial_weight={initial_weight})"
    )


def test_weights_sum_to_one_after_promote() -> None:
    """**Validates: Requirements 10.1, 10.3**

    Property 9: After promote(), canary_weight + baseline_weight == 1.0.
    """
    controller = CanaryController(new_version="v2.0.0", baseline_version="v1.0.0")
    controller.start_canary(0.10)
    controller.promote()

    total = controller.canary_weight + controller.baseline_weight
    assert math.isclose(total, 1.0, abs_tol=1e-9), (
        f"Expected weights to sum to 1.0 after promote(), got {total}"
    )
    assert controller.canary_weight == 1.0
    assert controller.baseline_weight == 0.0


def test_weights_sum_to_one_after_rollback() -> None:
    """**Validates: Requirements 10.1, 10.3**

    Property 9: After rollback(), canary_weight + baseline_weight == 1.0.
    """
    controller = CanaryController(new_version="v2.0.0", baseline_version="v1.0.0")
    controller.start_canary(0.10)
    controller.rollback()

    total = controller.canary_weight + controller.baseline_weight
    assert math.isclose(total, 1.0, abs_tol=1e-9), (
        f"Expected weights to sum to 1.0 after rollback(), got {total}"
    )
    assert controller.canary_weight == 0.0
    assert controller.baseline_weight == 1.0


@given(initial_weight=weight_strategy)
@settings(max_examples=300)
def test_weights_sum_to_one_after_promote_any_initial(initial_weight: float) -> None:
    """**Validates: Requirements 10.1, 10.3**

    Property 9: For any initial_weight, promote() always results in weights summing to 1.0.
    """
    controller = CanaryController(new_version="v2.0.0", baseline_version="v1.0.0")
    controller.start_canary(initial_weight)
    controller.promote()

    total = controller.canary_weight + controller.baseline_weight
    assert math.isclose(total, 1.0, abs_tol=1e-9), (
        f"Expected weights to sum to 1.0 after promote(), got {total} "
        f"(initial_weight={initial_weight})"
    )


@given(initial_weight=weight_strategy)
@settings(max_examples=300)
def test_weights_sum_to_one_after_rollback_any_initial(initial_weight: float) -> None:
    """**Validates: Requirements 10.1, 10.3**

    Property 9: For any initial_weight, rollback() always results in weights summing to 1.0.
    """
    controller = CanaryController(new_version="v2.0.0", baseline_version="v1.0.0")
    controller.start_canary(initial_weight)
    controller.rollback()

    total = controller.canary_weight + controller.baseline_weight
    assert math.isclose(total, 1.0, abs_tol=1e-9), (
        f"Expected weights to sum to 1.0 after rollback(), got {total} "
        f"(initial_weight={initial_weight})"
    )


# ---------------------------------------------------------------------------
# Initial state invariant
# ---------------------------------------------------------------------------


def test_initial_weights_sum_to_one() -> None:
    """**Validates: Requirements 10.1, 10.3**

    Property 9: A freshly created CanaryController starts with weights summing to 1.0.
    """
    controller = CanaryController(new_version="v2.0.0", baseline_version="v1.0.0")
    total = controller.canary_weight + controller.baseline_weight
    assert math.isclose(total, 1.0, abs_tol=1e-9), (
        f"Expected initial weights to sum to 1.0, got {total}"
    )


# ---------------------------------------------------------------------------
# Pure floating-point property: w + (1 - w) == 1.0
# ---------------------------------------------------------------------------


@given(w=weight_strategy)
@settings(max_examples=500)
def test_pure_float_complement_sums_to_one(w: float) -> None:
    """**Validates: Requirements 10.1, 10.3**

    Pure property: for any weight w in [0, 1], w + (1 - w) == 1.0 within
    floating-point tolerance.  This validates the arithmetic used in
    start_canary's baseline_weight computation.
    """
    complement = 1.0 - w
    total = w + complement
    assert math.isclose(total, 1.0, abs_tol=1e-9), (
        f"Expected w + (1 - w) == 1.0, got {w} + {complement} = {total}"
    )


# ---------------------------------------------------------------------------
# Property 10: After rollback, 100% of traffic is routed to baseline
# ---------------------------------------------------------------------------


@given(initial_weight=weight_strategy)
@settings(max_examples=500)
def test_rollback_completeness(initial_weight: float) -> None:
    """**Validates: Requirements 10.4**

    Property 10: After a rollback, 100% of traffic is routed to the baseline
    version and canary weight == 0 for any arbitrary initial_weight in [0, 1].

    Asserts exact equality (not just close-to) to confirm the rollback sets
    canary_weight to exactly 0.0 and baseline_weight to exactly 1.0.
    """
    controller = CanaryController(new_version="v2.0.0", baseline_version="v1.0.0")
    controller.start_canary(initial_weight)
    controller.rollback()

    assert controller.canary_weight == 0.0, (
        f"Expected canary_weight == 0.0 after rollback, "
        f"got {controller.canary_weight} (initial_weight={initial_weight})"
    )
    assert controller.baseline_weight == 1.0, (
        f"Expected baseline_weight == 1.0 after rollback, "
        f"got {controller.baseline_weight} (initial_weight={initial_weight})"
    )
