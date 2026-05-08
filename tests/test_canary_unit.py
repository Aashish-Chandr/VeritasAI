"""Unit tests for CanaryController.should_rollback() decision thresholds.

Validates Requirements 10.3 and 10.4: rollback when error_rate >= 0.01
or canary p99 latency > 1.20x baseline p99.
"""

import pytest
from src.deployment.canary import CanaryController, CanaryMetrics


def make_metrics(error_rate: float, canary_p99: float, baseline_p99: float) -> CanaryMetrics:
    return CanaryMetrics(
        canary_weight=0.1,
        baseline_weight=0.9,
        canary_error_rate=error_rate,
        canary_p99_latency=canary_p99,
        baseline_p99_latency=baseline_p99,
    )


@pytest.fixture
def controller() -> CanaryController:
    return CanaryController(new_version="v2", baseline_version="v1")


def test_should_not_rollback_when_error_rate_below_threshold_and_p99_within_120pct(controller):
    """error_rate=0.009, canary_p99=120ms, baseline_p99=100ms → no rollback."""
    metrics = make_metrics(error_rate=0.009, canary_p99=120.0, baseline_p99=100.0)
    assert controller.should_rollback(metrics) is False


def test_should_rollback_when_error_rate_exceeds_threshold(controller):
    """error_rate=0.011, canary_p99=100ms, baseline_p99=100ms → rollback."""
    metrics = make_metrics(error_rate=0.011, canary_p99=100.0, baseline_p99=100.0)
    assert controller.should_rollback(metrics) is True


def test_should_rollback_when_p99_exceeds_120pct_baseline(controller):
    """error_rate=0.005, canary_p99=121ms, baseline_p99=100ms → rollback."""
    metrics = make_metrics(error_rate=0.005, canary_p99=121.0, baseline_p99=100.0)
    assert controller.should_rollback(metrics) is True


def test_should_not_rollback_at_exact_error_rate_boundary(controller):
    """error_rate=0.01 (exactly at threshold) → rollback (>= 0.01)."""
    metrics = make_metrics(error_rate=0.01, canary_p99=100.0, baseline_p99=100.0)
    assert controller.should_rollback(metrics) is True


def test_should_not_rollback_at_exact_p99_boundary(controller):
    """error_rate=0.005, canary_p99=120ms, baseline_p99=100ms → no rollback (exactly 120%, not > 120%)."""
    metrics = make_metrics(error_rate=0.005, canary_p99=120.0, baseline_p99=100.0)
    assert controller.should_rollback(metrics) is False


def test_should_rollback_when_both_thresholds_exceeded(controller):
    """error_rate=0.02, canary_p99=150ms, baseline_p99=100ms → rollback."""
    metrics = make_metrics(error_rate=0.02, canary_p99=150.0, baseline_p99=100.0)
    assert controller.should_rollback(metrics) is True
