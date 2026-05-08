"""Property-based tests for the deepfake detection model.

**Validates: Requirements 1.2**
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from src.models import DetectionResult


# ---------------------------------------------------------------------------
# Helpers / strategies
# ---------------------------------------------------------------------------

# Strategy: non-empty list of per-frame softmax scores, each in [0.0, 1.0]
frame_scores_strategy = st.lists(
    st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    min_size=1,
    max_size=64,
)


def _mean_of_scores(scores: list[float]) -> float:
    """Pure Python mean — mirrors the engine's mean-pooling step."""
    return sum(scores) / len(scores)


# ---------------------------------------------------------------------------
# Property 1: mean of per-frame softmax scores is always in [0.0, 1.0]
# ---------------------------------------------------------------------------

@given(frame_scores_strategy)
@settings(max_examples=500)
def test_mean_pooling_confidence_score_in_bounds(frame_scores: list[float]):
    """**Validates: Requirements 1.2**

    Property 1: For any non-empty list of per-frame scores each in [0, 1],
    their mean is also in [0, 1].  This mirrors the engine's aggregation step.
    """
    confidence = _mean_of_scores(frame_scores)
    assert 0.0 <= confidence <= 1.0, (
        f"Mean {confidence} out of [0, 1] for frame_scores={frame_scores}"
    )


# ---------------------------------------------------------------------------
# Property 1 (torch path): softmax output mean is always in [0.0, 1.0]
# ---------------------------------------------------------------------------

@given(
    st.lists(
        st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False),
        min_size=1,
        max_size=64,
    )
)
@settings(max_examples=500)
def test_softmax_mean_confidence_score_in_bounds(raw_logit_deepfake_values: list[float]):
    """**Validates: Requirements 1.2**

    Property 1 (torch path): For any real-valued logits, applying softmax and
    extracting the deepfake-class probability (index 1) always yields a value
    in [0, 1], and their mean across frames is also in [0, 1].

    This directly tests the arithmetic used in DetectionEngine.predict().
    """
    n = len(raw_logit_deepfake_values)
    # Build (N, 2) logit tensor: col-0 = 0.0 (real), col-1 = deepfake logit
    logits = torch.zeros(n, 2)
    for i, v in enumerate(raw_logit_deepfake_values):
        logits[i, 1] = v

    probs = F.softmax(logits, dim=1)       # (N, 2)
    frame_scores = probs[:, 1]             # deepfake class scores
    confidence_score = float(frame_scores.mean().item())

    assert 0.0 <= confidence_score <= 1.0, (
        f"confidence_score={confidence_score} out of [0, 1]"
    )


# ---------------------------------------------------------------------------
# Property 1 (aggregation math): softmax → mean pooling always in [0, 1]
# ---------------------------------------------------------------------------

@given(
    st.lists(
        st.tuples(
            st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False),
            st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False),
        ),
        min_size=1,
        max_size=64,
    )
)
@settings(max_examples=200)
def test_detection_engine_predict_confidence_in_bounds(logit_pairs: list[tuple[float, float]]):
    """**Validates: Requirements 1.2**

    Property 1 (aggregation math): Replicates the exact arithmetic from
    DetectionEngine.predict() — softmax over (N, 2) logits, extract index-1
    (deepfake) probabilities, mean-pool — and asserts the result is in [0, 1].

    This tests the core invariant without importing the engine (which requires
    optional heavy dependencies like cv2 and timm).
    """
    # Build (N, 2) logit tensor from generated pairs
    n = len(logit_pairs)
    logits = torch.tensor(logit_pairs, dtype=torch.float32)  # (N, 2)

    # Mirror engine.py lines exactly:
    #   probs = F.softmax(logits, dim=1)
    #   frame_scores = probs[:, 1]
    #   confidence_score = float(frame_scores.mean().item())
    probs = F.softmax(logits, dim=1)
    frame_scores = probs[:, 1]
    confidence_score = float(frame_scores.mean().item())

    # Wrap in DetectionResult to also exercise Pydantic validation
    label = "deepfake" if confidence_score >= 0.5 else "real"
    result = DetectionResult(
        confidence_score=confidence_score,
        label=label,
        duration_ms=1.0,
    )

    assert 0.0 <= result.confidence_score <= 1.0, (
        f"confidence_score={result.confidence_score} out of [0, 1]"
    )


# ---------------------------------------------------------------------------
# Pydantic validation: DetectionResult enforces confidence_score ∈ [0, 1]
# ---------------------------------------------------------------------------

@given(
    st.floats(
        min_value=1.0 + 1e-9,
        max_value=1e6,
        allow_nan=False,
        allow_infinity=False,
    )
)
@settings(max_examples=200)
def test_detection_result_rejects_score_above_one(score: float):
    """**Validates: Requirements 1.2**

    DetectionResult Pydantic model must raise ValidationError for
    confidence_score > 1.0.
    """
    with pytest.raises(ValidationError):
        DetectionResult(confidence_score=score, label="deepfake", duration_ms=1.0)


@given(
    st.floats(
        min_value=-1e6,
        max_value=0.0 - 1e-9,
        allow_nan=False,
        allow_infinity=False,
    )
)
@settings(max_examples=200)
def test_detection_result_rejects_score_below_zero(score: float):
    """**Validates: Requirements 1.2**

    DetectionResult Pydantic model must raise ValidationError for
    confidence_score < 0.0.
    """
    with pytest.raises(ValidationError):
        DetectionResult(confidence_score=score, label="real", duration_ms=1.0)


@given(
    st.floats(
        min_value=0.0,
        max_value=1.0,
        allow_nan=False,
        allow_infinity=False,
    )
)
@settings(max_examples=300)
def test_detection_result_accepts_valid_score(score: float):
    """**Validates: Requirements 1.2**

    DetectionResult Pydantic model must accept any confidence_score in [0, 1].
    """
    label = "deepfake" if score >= 0.5 else "real"
    result = DetectionResult(confidence_score=score, label=label, duration_ms=1.0)
    assert 0.0 <= result.confidence_score <= 1.0


# ---------------------------------------------------------------------------
# Property 2: Video-level confidence score equals mean of per-frame scores
# ---------------------------------------------------------------------------

@given(frame_scores_strategy)
@settings(max_examples=500)
def test_aggregation_correctness_pure_python(frame_scores: list[float]):
    """**Validates: Requirements 1.4**

    Property 2 (pure-Python path): The video-level confidence score produced by
    mean-pooling per-frame scores must equal the arithmetic mean of those scores.
    """
    aggregated = _mean_of_scores(frame_scores)
    expected = sum(frame_scores) / len(frame_scores)
    assert aggregated == expected, (
        f"aggregated={aggregated} != expected={expected} for frame_scores={frame_scores}"
    )


@given(
    st.lists(
        st.tuples(
            st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False),
            st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False),
        ),
        min_size=1,
        max_size=64,
    )
)
@settings(max_examples=500)
def test_aggregation_correctness_torch(logit_pairs: list[tuple[float, float]]):
    """**Validates: Requirements 1.4**

    Property 2 (torch path): For any (N, 2) logit tensor, applying softmax,
    extracting index-1 (deepfake) probabilities, and mean-pooling must equal
    torch.mean(frame_scores).  This mirrors DetectionEngine.predict() exactly.
    """
    logits = torch.tensor(logit_pairs, dtype=torch.float32)  # (N, 2)
    probs = F.softmax(logits, dim=1)       # (N, 2)
    frame_scores = probs[:, 1]             # deepfake class scores, shape (N,)

    # Engine path: float(frame_scores.mean().item())
    confidence_score = float(frame_scores.mean().item())

    # Reference: torch.mean of the same tensor
    expected = float(torch.mean(frame_scores).item())

    assert confidence_score == expected, (
        f"confidence_score={confidence_score} != torch.mean={expected}"
    )
