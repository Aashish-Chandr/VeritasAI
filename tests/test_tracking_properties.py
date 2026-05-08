"""Property-based tests for MLflow model lifecycle ordering.

**Validates: Requirements 3.4, 3.5**
"""

from __future__ import annotations

import sys
import types
from unittest.mock import MagicMock, call, patch

from hypothesis import given, settings
from hypothesis import strategies as st


# ---------------------------------------------------------------------------
# Inject mlflow stubs before importing src.pipeline.tracking
# ---------------------------------------------------------------------------

def _ensure_mlflow_stubs() -> None:
    """Insert minimal mlflow stubs so tracking.py can be imported without a real MLflow install."""
    # Top-level mlflow stub
    if "mlflow" not in sys.modules or not hasattr(sys.modules["mlflow"], "set_tracking_uri"):
        mlflow_stub = types.ModuleType("mlflow")
        mlflow_stub.set_tracking_uri = MagicMock()
        mlflow_stub.set_experiment = MagicMock()
        mlflow_stub.start_run = MagicMock()
        mlflow_stub.log_param = MagicMock()
        mlflow_stub.log_metrics = MagicMock()
        mlflow_stub.register_model = MagicMock()
        mlflow_stub.ActiveRun = MagicMock()
        sys.modules["mlflow"] = mlflow_stub

    # mlflow.tracking sub-module
    if "mlflow.tracking" not in sys.modules:
        tracking_stub = types.ModuleType("mlflow.tracking")
        tracking_stub.MlflowClient = MagicMock()
        sys.modules["mlflow.tracking"] = tracking_stub
        sys.modules["mlflow"].tracking = tracking_stub  # type: ignore[attr-defined]


_ensure_mlflow_stubs()

# Safe to import now
import src.pipeline.tracking as tracking_module  # noqa: E402
from src.pipeline.tracking import promote_model  # noqa: E402


# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------

# Model version numbers as positive integers represented as strings
version_number_strategy = st.integers(min_value=1, max_value=9999).map(str)

# A list of existing Production version numbers (may be empty)
existing_production_versions_strategy = st.lists(
    version_number_strategy,
    min_size=0,
    max_size=10,
    unique=True,
)


# ---------------------------------------------------------------------------
# Helper: build a mock MlflowClient
# ---------------------------------------------------------------------------

def _make_mock_client(existing_prod_versions: list[str]) -> MagicMock:
    """Return a MagicMock MlflowClient pre-configured with existing Production versions."""
    mock_client = MagicMock()

    # Build mock version objects for each existing Production version
    mock_versions = []
    for v in existing_prod_versions:
        mv = MagicMock()
        mv.version = v
        mock_versions.append(mv)

    mock_client.get_latest_versions.return_value = mock_versions
    return mock_client


# ---------------------------------------------------------------------------
# Property 4: Promoting to Production archives all previous Production versions
# ---------------------------------------------------------------------------

@given(
    existing_prod_versions=existing_production_versions_strategy,
    new_version=version_number_strategy,
)
@settings(max_examples=300)
def test_promote_to_production_archives_previous_versions(
    existing_prod_versions: list[str],
    new_version: str,
) -> None:
    """**Validates: Requirements 3.4, 3.5**

    Property 4: Promoting a version to Production always moves every previous
    Production version (except the new one itself) to Archived.  After the
    call there must be exactly one Production version — the newly promoted one
    — and no orphaned Production versions remain.
    """
    mock_client = _make_mock_client(existing_prod_versions)
    model_name = "deepfake-detector"

    with patch.object(tracking_module, "MlflowClient", return_value=mock_client):
        promote_model(new_version, "Production")

    # --- Assert 1: get_latest_versions was called to discover current Production ---
    mock_client.get_latest_versions.assert_called_once_with(model_name, stages=["Production"])

    # --- Assert 2: every previous Production version (≠ new_version) was archived ---
    versions_to_archive = [v for v in existing_prod_versions if v != new_version]

    expected_archive_calls = [
        call(name=model_name, version=v, stage="Archived")
        for v in versions_to_archive
    ]

    actual_calls = mock_client.transition_model_version_stage.call_args_list

    for expected_call in expected_archive_calls:
        assert expected_call in actual_calls, (
            f"Expected archive call {expected_call} not found in {actual_calls}. "
            f"existing_prod_versions={existing_prod_versions}, new_version={new_version}"
        )

    # --- Assert 3: the new version is promoted to Production exactly once ---
    promotion_call = call(name=model_name, version=new_version, stage="Production")
    assert promotion_call in actual_calls, (
        f"Expected promotion call {promotion_call} not found in {actual_calls}. "
        f"existing_prod_versions={existing_prod_versions}, new_version={new_version}"
    )

    # --- Assert 4: no other versions were transitioned to Production ---
    production_transitions = [
        c for c in actual_calls
        if c.kwargs.get("stage") == "Production"
    ]
    assert len(production_transitions) == 1, (
        f"Expected exactly 1 transition to Production, got {len(production_transitions)}: "
        f"{production_transitions}. "
        f"existing_prod_versions={existing_prod_versions}, new_version={new_version}"
    )

    # --- Assert 5: total call count matches expected (archive + promote) ---
    expected_total_calls = len(versions_to_archive) + 1  # archives + final promotion
    assert len(actual_calls) == expected_total_calls, (
        f"Expected {expected_total_calls} total transition calls, got {len(actual_calls)}: "
        f"{actual_calls}. "
        f"existing_prod_versions={existing_prod_versions}, new_version={new_version}"
    )


# ---------------------------------------------------------------------------
# Property 4 (edge case): new_version already listed in Production is not archived
# ---------------------------------------------------------------------------

@given(
    other_prod_versions=st.lists(
        version_number_strategy,
        min_size=0,
        max_size=5,
        unique=True,
    ),
    new_version=version_number_strategy,
)
@settings(max_examples=200)
def test_promote_does_not_archive_new_version_itself(
    other_prod_versions: list[str],
    new_version: str,
) -> None:
    """**Validates: Requirements 3.4, 3.5**

    Property 4 (edge case): When the new version is already listed among the
    current Production versions, it must NOT be transitioned to Archived —
    only the other Production versions should be archived.
    """
    # Include new_version in the existing Production list (deduplicated)
    existing_prod_versions = list(dict.fromkeys([new_version] + other_prod_versions))
    mock_client = _make_mock_client(existing_prod_versions)
    model_name = "deepfake-detector"

    with patch.object(tracking_module, "MlflowClient", return_value=mock_client):
        promote_model(new_version, "Production")

    actual_calls = mock_client.transition_model_version_stage.call_args_list

    # new_version must never be transitioned to Archived
    archive_call_for_new = call(name=model_name, version=new_version, stage="Archived")
    assert archive_call_for_new not in actual_calls, (
        f"new_version={new_version!r} was incorrectly archived. calls={actual_calls}"
    )


# ---------------------------------------------------------------------------
# Property 4 (non-Production stage): no archiving when promoting to Staging/Archived
# ---------------------------------------------------------------------------

@given(
    existing_prod_versions=existing_production_versions_strategy,
    new_version=version_number_strategy,
    stage=st.sampled_from(["Staging", "Archived"]),
)
@settings(max_examples=200)
def test_non_production_promotion_does_not_archive(
    existing_prod_versions: list[str],
    new_version: str,
    stage: str,
) -> None:
    """**Validates: Requirements 3.4, 3.5**

    Property 4 (non-Production): Promoting to Staging or Archived must NOT
    trigger any archiving of existing Production versions.  The archiving
    logic is exclusive to Production promotions.
    """
    mock_client = _make_mock_client(existing_prod_versions)
    model_name = "deepfake-detector"

    with patch.object(tracking_module, "MlflowClient", return_value=mock_client):
        promote_model(new_version, stage)

    # get_latest_versions should NOT be called for non-Production stages
    mock_client.get_latest_versions.assert_not_called()

    # Only one transition call: the direct stage transition for new_version
    actual_calls = mock_client.transition_model_version_stage.call_args_list
    assert len(actual_calls) == 1, (
        f"Expected exactly 1 transition call for stage={stage!r}, got {len(actual_calls)}: "
        f"{actual_calls}"
    )
    assert actual_calls[0] == call(name=model_name, version=new_version, stage=stage), (
        f"Unexpected transition call: {actual_calls[0]}"
    )
