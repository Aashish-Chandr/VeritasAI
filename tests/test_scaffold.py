"""Unit tests for Task 1: core interfaces and configuration."""

import os
from datetime import datetime

import pytest

from src.models import DetectionResult, DriftAlert, LoopState, MediaInput
from src.config import Settings


# ---------------------------------------------------------------------------
# MediaInput
# ---------------------------------------------------------------------------

def test_media_input_fields():
    m = MediaInput(filename="clip.mp4", content_type="video/mp4")
    assert m.filename == "clip.mp4"
    assert m.content_type == "video/mp4"


# ---------------------------------------------------------------------------
# DetectionResult
# ---------------------------------------------------------------------------

def test_detection_result_real():
    r = DetectionResult(confidence_score=0.1, label="real", duration_ms=42.5)
    assert r.label == "real"
    assert 0.0 <= r.confidence_score <= 1.0
    assert r.duration_ms > 0


def test_detection_result_deepfake():
    r = DetectionResult(confidence_score=0.95, label="deepfake", duration_ms=100.0)
    assert r.label == "deepfake"


def test_detection_result_confidence_bounds():
    with pytest.raises(Exception):
        DetectionResult(confidence_score=1.5, label="deepfake", duration_ms=10.0)
    with pytest.raises(Exception):
        DetectionResult(confidence_score=-0.1, label="real", duration_ms=10.0)


def test_detection_result_invalid_label():
    with pytest.raises(Exception):
        DetectionResult(confidence_score=0.5, label="unknown", duration_ms=10.0)  # type: ignore


def test_detection_result_duration_positive():
    with pytest.raises(Exception):
        DetectionResult(confidence_score=0.5, label="real", duration_ms=0.0)


# ---------------------------------------------------------------------------
# DriftAlert
# ---------------------------------------------------------------------------

def test_drift_alert_fields():
    alert = DriftAlert(
        metric_name="psi",
        observed=0.35,
        threshold=0.2,
        window_size=1000,
    )
    assert alert.metric_name == "psi"
    assert alert.observed == 0.35
    assert isinstance(alert.utc_timestamp, datetime)


# ---------------------------------------------------------------------------
# LoopState
# ---------------------------------------------------------------------------

def test_loop_state_default():
    ls = LoopState()
    assert ls.state == "idle"


def test_loop_state_transitions():
    for state in ("idle", "retraining", "canary", "failed"):
        ls = LoopState(state=state)  # type: ignore[arg-type]
        assert ls.state == state


def test_loop_state_invalid():
    with pytest.raises(Exception):
        LoopState(state="running")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

def test_settings_defaults():
    s = Settings()
    assert s.model_arch in ("vit_base_patch16_224", "efficientnetv2_s")
    assert 0.0 <= s.confidence_threshold <= 1.0
    assert s.max_file_bytes > 0
    assert s.drift_window_size > 0
    assert 0.0 <= s.drift_threshold
    assert 0.0 <= s.canary_initial_weight <= 1.0
    assert 0.0 <= s.retrain_auc_threshold <= 1.0


def test_settings_env_override(monkeypatch):
    monkeypatch.setenv("MODEL_ARCH", "efficientnetv2_s")
    monkeypatch.setenv("CONFIDENCE_THRESHOLD", "0.7")
    s = Settings()
    assert s.model_arch == "efficientnetv2_s"
    assert s.confidence_threshold == pytest.approx(0.7)


def test_settings_invalid_arch(monkeypatch):
    monkeypatch.setenv("MODEL_ARCH", "resnet50")
    with pytest.raises(Exception):
        Settings()
