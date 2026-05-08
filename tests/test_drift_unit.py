"""Unit tests for DriftMonitor health watchdog (consecutive failure tracking).

**Validates: Requirements 8.4**
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from src.monitoring.drift import DriftHealthFailureAlert, DriftMonitor, DriftReport


def _make_monitor() -> DriftMonitor:
    """Return a DriftMonitor with one score in the window so evaluate() has data."""
    monitor = DriftMonitor()
    monitor.add_score(0.5)
    return monitor


# ---------------------------------------------------------------------------
# Test 1: alert emitted after exactly 5 consecutive failures
# ---------------------------------------------------------------------------


def test_health_watchdog_emits_alert_after_5_failures() -> None:
    """Mock _evaluate_internal to raise RuntimeError 5 times; assert callback called
    with DriftHealthFailureAlert after the 5th failure.
    """
    monitor = _make_monitor()
    callback = MagicMock()
    monitor.set_health_failure_callback(callback)

    error = RuntimeError("evaluation error")

    with patch.object(monitor, "_evaluate_internal", side_effect=error):
        for _ in range(5):
            with pytest.raises(RuntimeError):
                monitor.evaluate()

    callback.assert_called_once()
    alert = callback.call_args[0][0]
    assert isinstance(alert, DriftHealthFailureAlert)
    assert alert.consecutive_failures == 5


# ---------------------------------------------------------------------------
# Test 2: alert NOT emitted before 5 consecutive failures
# ---------------------------------------------------------------------------


def test_health_watchdog_not_emitted_before_5_failures() -> None:
    """Mock _evaluate_internal to raise 4 times; assert callback is never called."""
    monitor = _make_monitor()
    callback = MagicMock()
    monitor.set_health_failure_callback(callback)

    error = RuntimeError("evaluation error")

    with patch.object(monitor, "_evaluate_internal", side_effect=error):
        for _ in range(4):
            with pytest.raises(RuntimeError):
                monitor.evaluate()

    callback.assert_not_called()


# ---------------------------------------------------------------------------
# Test 3: alert emitted on every failure at or after the 5th
# ---------------------------------------------------------------------------


def test_health_watchdog_emits_on_every_failure_after_5() -> None:
    """Mock _evaluate_internal to raise 7 times; assert callback called 3 times
    (on failures 5, 6, and 7).
    """
    monitor = _make_monitor()
    callback = MagicMock()
    monitor.set_health_failure_callback(callback)

    error = RuntimeError("evaluation error")

    with patch.object(monitor, "_evaluate_internal", side_effect=error):
        for _ in range(7):
            with pytest.raises(RuntimeError):
                monitor.evaluate()

    assert callback.call_count == 3


# ---------------------------------------------------------------------------
# Test 4: consecutive_failures resets to 0 on recovery
# ---------------------------------------------------------------------------


def test_health_watchdog_resets_on_recovery() -> None:
    """Mock _evaluate_internal to raise 5 times then succeed; assert
    consecutive_failures resets to 0 after the successful call.
    """
    monitor = _make_monitor()
    callback = MagicMock()
    monitor.set_health_failure_callback(callback)

    error = RuntimeError("evaluation error")
    success_report = DriftReport(psi=0.0, js_divergence=0.0, window_size=1)

    side_effects = [error] * 5 + [success_report]

    with patch.object(monitor, "_evaluate_internal", side_effect=side_effects):
        for i in range(5):
            with pytest.raises(RuntimeError):
                monitor.evaluate()
        # 6th call succeeds
        monitor.evaluate()

    assert monitor._consecutive_failures == 0


# ---------------------------------------------------------------------------
# Test 5: evaluation resumes (returns DriftReport) after 5 failures
# ---------------------------------------------------------------------------


def test_health_watchdog_evaluation_resumes_after_failure() -> None:
    """After 5 failures, mock _evaluate_internal to succeed; assert evaluate()
    returns a DriftReport (evaluation continues normally).
    """
    monitor = _make_monitor()
    callback = MagicMock()
    monitor.set_health_failure_callback(callback)

    error = RuntimeError("evaluation error")
    success_report = DriftReport(psi=0.1, js_divergence=0.05, window_size=1)

    side_effects = [error] * 5 + [success_report]

    with patch.object(monitor, "_evaluate_internal", side_effect=side_effects):
        for _ in range(5):
            with pytest.raises(RuntimeError):
                monitor.evaluate()
        result = monitor.evaluate()

    assert isinstance(result, DriftReport)
    assert result.psi == 0.1
    assert result.js_divergence == 0.05


# ---------------------------------------------------------------------------
# Test 6: alert has correct fields (consecutive_failures=5, last_error message)
# ---------------------------------------------------------------------------


def test_health_watchdog_alert_has_correct_fields() -> None:
    """Assert DriftHealthFailureAlert has consecutive_failures=5 and last_error
    contains the original error message.
    """
    monitor = _make_monitor()
    callback = MagicMock()
    monitor.set_health_failure_callback(callback)

    error_message = "disk full: cannot compute drift"
    error = RuntimeError(error_message)

    with patch.object(monitor, "_evaluate_internal", side_effect=error):
        for _ in range(5):
            with pytest.raises(RuntimeError):
                monitor.evaluate()

    alert: DriftHealthFailureAlert = callback.call_args[0][0]
    assert alert.consecutive_failures == 5
    assert error_message in alert.last_error
