"""Unit tests for DVC error handling in checkout_dataset.

**Validates: Requirements 2.4**
"""

from __future__ import annotations

import subprocess
from unittest.mock import MagicMock, patch

import pytest

from src.config import settings
from src.pipeline.data import DatasetFetchError, checkout_dataset


def _make_called_process_error() -> subprocess.CalledProcessError:
    return subprocess.CalledProcessError(
        returncode=1,
        cmd=["dvc", "checkout"],
        output=b"",
        stderr=b"Unable to connect to S3",
    )


def test_checkout_dataset_s3_unreachable_raises_dataset_fetch_error() -> None:
    """Mock subprocess.run to raise CalledProcessError (S3 unreachable) → DatasetFetchError raised."""
    with patch("subprocess.run", side_effect=_make_called_process_error()):
        with pytest.raises(DatasetFetchError):
            checkout_dataset("abc123")


def test_checkout_dataset_error_has_correct_remote_name() -> None:
    """DatasetFetchError.remote_name must match settings.s3_bucket."""
    with patch("subprocess.run", side_effect=_make_called_process_error()):
        with pytest.raises(DatasetFetchError) as exc_info:
            checkout_dataset("abc123")
    assert exc_info.value.remote_name == settings.s3_bucket


def test_checkout_dataset_error_has_correct_version() -> None:
    """DatasetFetchError.version must match the requested dvc_commit_hash."""
    commit_hash = "deadbeef42"
    with patch("subprocess.run", side_effect=_make_called_process_error()):
        with pytest.raises(DatasetFetchError) as exc_info:
            checkout_dataset(commit_hash)
    assert exc_info.value.version == commit_hash


def test_checkout_dataset_success() -> None:
    """Mock subprocess.run to succeed → no exception raised."""
    mock_result = MagicMock()
    mock_result.returncode = 0
    with patch("subprocess.run", return_value=mock_result):
        checkout_dataset("abc123")  # should not raise


def test_checkout_dataset_generic_exception_wrapped() -> None:
    """Mock subprocess.run to raise a generic Exception → DatasetFetchError raised."""
    with patch("subprocess.run", side_effect=RuntimeError("unexpected failure")):
        with pytest.raises(DatasetFetchError):
            checkout_dataset("abc123")
