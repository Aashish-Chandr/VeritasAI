"""Loop state machine for the autonomous MLOps self-healing loop.

States: idle | retraining | canary | failed
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from enum import Enum
from typing import Dict, Tuple

from pydantic import BaseModel, Field

from src.models import LoopState

logger = logging.getLogger(__name__)


class HumanReviewAlert(BaseModel):
    """Alert emitted when the deployment loop encounters a stage failure.

    Satisfies Requirement 11.4: on any stage failure the Production model is
    retained and a HumanReviewAlert is emitted with the failed stage and error
    details so that an operator can investigate.
    """

    failed_stage: str = Field(..., description="The loop stage that failed.")
    error_details: str = Field(..., description="String representation of the exception.")
    current_state: str = Field(..., description="Loop state after the failure transition.")
    utc_timestamp: datetime = Field(
        default_factory=lambda: datetime.now(tz=timezone.utc),
        description="UTC wall-clock time when the alert was emitted.",
    )


class LoopEvent(str, Enum):
    DRIFT_ALERT = "drift_alert"
    STAGING_PROMOTION = "staging_promotion"
    CANARY_PROMOTION = "canary_promotion"
    STAGE_ERROR = "stage_error"


class InvalidTransitionError(Exception):
    """Raised when an undefined (state, event) transition is attempted."""


# Maps (current_state, event) -> next_state
TRANSITIONS: Dict[Tuple[str, LoopEvent], str] = {
    ("idle", LoopEvent.DRIFT_ALERT): "retraining",
    ("retraining", LoopEvent.STAGING_PROMOTION): "canary",
    ("canary", LoopEvent.CANARY_PROMOTION): "idle",
    ("idle", LoopEvent.STAGE_ERROR): "failed",
    ("retraining", LoopEvent.STAGE_ERROR): "failed",
    ("canary", LoopEvent.STAGE_ERROR): "failed",
    ("failed", LoopEvent.STAGE_ERROR): "failed",
}


class LoopStateManager:
    """Manages the current state of the MLOps self-healing loop."""

    def __init__(self) -> None:
        self._state: str = "idle"
        self._updated_at: datetime = datetime.utcnow()

    def get_state(self) -> LoopState:
        """Return the current loop state as a LoopState model."""
        return LoopState(state=self._state, updated_at=self._updated_at)  # type: ignore[arg-type]

    def transition(self, event: LoopEvent) -> LoopState:
        """Apply a transition for the given event.

        Returns the new LoopState.
        Raises InvalidTransitionError if the (state, event) pair is not defined.
        """
        key = (self._state, event)
        if key not in TRANSITIONS:
            raise InvalidTransitionError(
                f"No transition defined for state={self._state!r}, event={event!r}"
            )
        self._state = TRANSITIONS[key]
        self._updated_at = datetime.utcnow()
        return self.get_state()

    def reset(self) -> None:
        """Reset the state machine back to 'idle'."""
        self._state = "idle"
        self._updated_at = datetime.utcnow()

    def handle_failure(self, failed_stage: str, error: Exception) -> HumanReviewAlert:
        """Transition to 'failed' state and emit a HumanReviewAlert.

        Satisfies Requirement 11.4: on any stage failure the state is set to
        'failed' (retaining the Production model) and a HumanReviewAlert is
        emitted with the failed stage and error details.

        Args:
            failed_stage: Human-readable name of the stage that failed.
            error: The exception that caused the failure.

        Returns:
            The :class:`HumanReviewAlert` that was created and logged.
        """
        self.transition(LoopEvent.STAGE_ERROR)
        alert = HumanReviewAlert(
            failed_stage=failed_stage,
            error_details=str(error),
            current_state=self._state,
        )
        logger.warning("HumanReviewAlert: %s", alert.model_dump(mode="json"))
        return alert


# Module-level singleton
loop_state_manager = LoopStateManager()


def handle_loop_failure(failed_stage: str, error: Exception) -> HumanReviewAlert:
    """Module-level convenience wrapper around :meth:`LoopStateManager.handle_failure`.

    Args:
        failed_stage: Human-readable name of the stage that failed.
        error: The exception that caused the failure.

    Returns:
        The :class:`HumanReviewAlert` emitted by the state manager.
    """
    return loop_state_manager.handle_failure(failed_stage, error)
