"""Property-based tests for DriftMonitor alert threshold invariant.

**Validates: Requirements 8.1, 8.2**
"""

from __future__ import annotations

from unittest.mock import patch

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from src.monitoring.drift import DriftMonitor


# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------

threshold_strategy = st.floats(
    min_value=0.0,
    max_value=1.0,
    allow_nan=False,
    allow_infinity=False,
)

metric_strategy = st.floats(
    min_value=0.0,
    max_value=1.0,
    allow_nan=False,
    allow_infinity=False,
)


# ---------------------------------------------------------------------------
# Property 6: DriftMonitor emits an alert iff the computed metric strictly
# exceeds the configured threshold.
# ---------------------------------------------------------------------------


@given(threshold=threshold_strategy, metric=metric_strategy)
@settings(max_examples=500)
def test_psi_alert_emitted_iff_metric_exceeds_threshold(
    threshold: float, metric: float
) -> None:
    """**Validates: Requirements 8.1, 8.2**

    Property 6 (PSI path): DriftMonitor emits a PSI alert if and only if the
    computed PSI value strictly exceeds the configured threshold.

    We mock _compute_psi to return the generated metric value and mock
    jensenshannon to return 0.0 (below any threshold ≥ 0) so only the PSI
    alert path is exercised.
    """
    monitor = DriftMonitor()
    # Add at least one score so evaluate() has data to work with.
    monitor.add_score(0.5)

    with patch("src.monitoring.drift.settings") as mock_settings, \
         patch("src.monitoring.drift._compute_psi", return_value=metric), \
         patch("src.monitoring.drift.jensenshannon", return_value=0.0):

        mock_settings.drift_threshold = threshold
        mock_settings.drift_window_size = 1000

        report = monitor.evaluate()

    psi_alerts = [a for a in report.alerts if a.metric_name == "psi"]

    if metric > threshold:
        assert len(psi_alerts) == 1, (
            f"Expected PSI alert when metric={metric} > threshold={threshold}, "
            f"but got {len(psi_alerts)} PSI alerts."
        )
        assert psi_alerts[0].observed == metric
        assert psi_alerts[0].threshold == threshold
    else:
        assert len(psi_alerts) == 0, (
            f"Expected no PSI alert when metric={metric} <= threshold={threshold}, "
            f"but got {len(psi_alerts)} PSI alerts."
        )


@given(threshold=threshold_strategy, metric=metric_strategy)
@settings(max_examples=500)
def test_js_alert_emitted_iff_metric_exceeds_threshold(
    threshold: float, metric: float
) -> None:
    """**Validates: Requirements 8.1, 8.2**

    Property 6 (JS path): DriftMonitor emits a JS divergence alert if and only
    if the computed JS value strictly exceeds the configured threshold.

    We mock jensenshannon to return the generated metric value and mock
    _compute_psi to return 0.0 so only the JS alert path is exercised.
    """
    monitor = DriftMonitor()
    monitor.add_score(0.5)

    with patch("src.monitoring.drift.settings") as mock_settings, \
         patch("src.monitoring.drift._compute_psi", return_value=0.0), \
         patch("src.monitoring.drift.jensenshannon", return_value=metric):

        mock_settings.drift_threshold = threshold
        mock_settings.drift_window_size = 1000

        report = monitor.evaluate()

    js_alerts = [a for a in report.alerts if a.metric_name == "js_divergence"]

    if metric > threshold:
        assert len(js_alerts) == 1, (
            f"Expected JS alert when metric={metric} > threshold={threshold}, "
            f"but got {len(js_alerts)} JS alerts."
        )
        assert js_alerts[0].observed == metric
        assert js_alerts[0].threshold == threshold
    else:
        assert len(js_alerts) == 0, (
            f"Expected no JS alert when metric={metric} <= threshold={threshold}, "
            f"but got {len(js_alerts)} JS alerts."
        )


@given(threshold=threshold_strategy, metric=metric_strategy)
@settings(max_examples=500)
def test_both_metrics_alert_independently(
    threshold: float, metric: float
) -> None:
    """**Validates: Requirements 8.1, 8.2**

    Property 6 (combined path): When both PSI and JS return the same metric
    value, the total number of alerts equals 2 if metric > threshold, else 0.
    """
    monitor = DriftMonitor()
    monitor.add_score(0.5)

    with patch("src.monitoring.drift.settings") as mock_settings, \
         patch("src.monitoring.drift._compute_psi", return_value=metric), \
         patch("src.monitoring.drift.jensenshannon", return_value=metric):

        mock_settings.drift_threshold = threshold
        mock_settings.drift_window_size = 1000

        report = monitor.evaluate()

    if metric > threshold:
        assert len(report.alerts) == 2, (
            f"Expected 2 alerts when metric={metric} > threshold={threshold}, "
            f"but got {len(report.alerts)}."
        )
    else:
        assert len(report.alerts) == 0, (
            f"Expected 0 alerts when metric={metric} <= threshold={threshold}, "
            f"but got {len(report.alerts)}."
        )


# ---------------------------------------------------------------------------
# Pure property: threshold comparison logic is strictly greater-than
# ---------------------------------------------------------------------------


@given(
    value=st.floats(
        min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False
    )
)
@settings(max_examples=300)
def test_alert_not_emitted_at_exact_threshold(value: float) -> None:
    """**Validates: Requirements 8.1, 8.2**

    Property 6 (boundary): When the metric equals the threshold exactly,
    no alert should be emitted (strict greater-than, not greater-than-or-equal).
    """
    monitor = DriftMonitor()
    monitor.add_score(0.5)

    with patch("src.monitoring.drift.settings") as mock_settings, \
         patch("src.monitoring.drift._compute_psi", return_value=value), \
         patch("src.monitoring.drift.jensenshannon", return_value=value):

        mock_settings.drift_threshold = value
        mock_settings.drift_window_size = 1000

        report = monitor.evaluate()

    assert len(report.alerts) == 0, (
        f"Expected no alerts when metric == threshold == {value}, "
        f"but got {len(report.alerts)} alerts."
    )


# ---------------------------------------------------------------------------
# Property 7: Sliding window size invariant
# The evaluation window always contains exactly min(n_samples, window_size) samples
# ---------------------------------------------------------------------------


@given(
    n_samples=st.integers(min_value=0, max_value=2000),
    window_size=st.integers(min_value=1, max_value=1000),
)
@settings(max_examples=500)
def test_sliding_window_size_invariant(n_samples: int, window_size: int) -> None:
    """**Validates: Requirements 8.1**

    Property 7: The evaluation window always contains exactly
    min(n_samples, window_size) samples after adding n_samples scores.
    """
    with patch("src.monitoring.drift.settings") as mock_settings:
        mock_settings.drift_window_size = window_size
        mock_settings.drift_threshold = 0.2
        monitor = DriftMonitor()
        # Override the deque maxlen to match the patched window_size
        from collections import deque as _deque
        monitor._window = _deque(maxlen=window_size)

    for i in range(n_samples):
        monitor.add_score(float(i % 100) / 100.0)

    expected = min(n_samples, window_size)
    assert monitor.get_window_size() == expected, (
        f"Expected window size {expected} after adding {n_samples} scores "
        f"with window_size={window_size}, got {monitor.get_window_size()}."
    )


def test_window_size_zero_scores() -> None:
    """Adding 0 scores → window size is 0."""
    with patch("src.monitoring.drift.settings") as mock_settings:
        mock_settings.drift_window_size = 100
        mock_settings.drift_threshold = 0.2
        monitor = DriftMonitor()
        from collections import deque as _deque
        monitor._window = _deque(maxlen=100)

    assert monitor.get_window_size() == 0


def test_window_size_exactly_window_size() -> None:
    """Adding exactly window_size scores → window size is window_size."""
    window_size = 50
    with patch("src.monitoring.drift.settings") as mock_settings:
        mock_settings.drift_window_size = window_size
        mock_settings.drift_threshold = 0.2
        monitor = DriftMonitor()
        from collections import deque as _deque
        monitor._window = _deque(maxlen=window_size)

    for i in range(window_size):
        monitor.add_score(float(i) / window_size)

    assert monitor.get_window_size() == window_size


def test_window_size_overflow_drops_oldest() -> None:
    """Adding window_size + 1 scores → window size is still window_size (oldest dropped)."""
    window_size = 50
    with patch("src.monitoring.drift.settings") as mock_settings:
        mock_settings.drift_window_size = window_size
        mock_settings.drift_threshold = 0.2
        monitor = DriftMonitor()
        from collections import deque as _deque
        monitor._window = _deque(maxlen=window_size)

    for i in range(window_size + 1):
        monitor.add_score(float(i) / (window_size + 1))

    assert monitor.get_window_size() == window_size
