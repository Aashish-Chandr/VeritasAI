"""Dataset versioning helpers using DVC."""

from __future__ import annotations

import subprocess
from pathlib import Path

from pydantic import BaseModel

from src.config import settings

# File extensions considered as media samples
_MEDIA_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tiff", ".webp",
    ".mp4", ".avi", ".mov", ".mkv", ".wmv", ".flv", ".webm",
}


class DatasetFetchError(Exception):
    """Raised when a dataset version cannot be fetched from the remote."""

    def __init__(self, remote_name: str, version: str) -> None:
        self.remote_name = remote_name
        self.version = version
        super().__init__(f"Failed to fetch dataset version '{version}' from remote '{remote_name}'")


class DatasetMeta(BaseModel):
    """Metadata recorded when a dataset version is registered."""

    path: str
    version_tag: str
    dvc_hash: str
    s3_path: str
    sample_count: int
    class_distribution: dict[str, int]


def checkout_dataset(dvc_commit_hash: str) -> None:
    """Restore a dataset to a specific DVC-tracked version.

    Args:
        dvc_commit_hash: The git/DVC commit hash identifying the dataset version.

    Raises:
        DatasetFetchError: If the remote (S3) is unreachable or any other error occurs.
    """
    try:
        subprocess.run(
            ["git", "checkout", dvc_commit_hash],
            capture_output=True,
            text=True,
            check=True,
        )
        subprocess.run(
            ["dvc", "checkout"],
            capture_output=True,
            text=True,
            check=True,
        )
    except Exception:
        raise DatasetFetchError(remote_name=settings.s3_bucket, version=dvc_commit_hash)


def register_dataset(path: str, version_tag: str) -> DatasetMeta:
    """Version a dataset directory with DVC and record its metadata.

    Args:
        path: Local path to the dataset directory or file.
        version_tag: Human-readable version label (e.g. "v1.0").

    Returns:
        DatasetMeta with DVC hash, S3 path, sample count, and class distribution.
    """
    dataset_path = Path(path)

    # Run `dvc add` to track the dataset
    result = subprocess.run(
        ["dvc", "add", str(dataset_path)],
        capture_output=True,
        text=True,
        check=True,
    )

    # Parse the generated .dvc file to extract the md5 hash
    dvc_file = Path(f"{dataset_path}.dvc")
    dvc_hash = _parse_dvc_hash(dvc_file)

    # Construct the S3 path
    s3_path = f"{settings.s3_bucket}/{dataset_path.name}"

    # Count samples and compute class distribution
    sample_count, class_distribution = _scan_dataset(dataset_path)

    return DatasetMeta(
        path=str(dataset_path),
        version_tag=version_tag,
        dvc_hash=dvc_hash,
        s3_path=s3_path,
        sample_count=sample_count,
        class_distribution=class_distribution,
    )


def _parse_dvc_hash(dvc_file: Path) -> str:
    """Extract the md5 hash from a .dvc file."""
    with dvc_file.open() as f:
        for line in f:
            stripped = line.strip()
            if stripped.startswith("md5:"):
                return stripped.split(":", 1)[1].strip()
    raise ValueError(f"Could not find md5 hash in {dvc_file}")


def _scan_dataset(dataset_path: Path) -> tuple[int, dict[str, int]]:
    """Count media files and compute class distribution.

    If the dataset directory contains subdirectories, each subdirectory is
    treated as a class label. Otherwise all files are counted under a single
    implicit class named after the directory itself.

    Args:
        dataset_path: Path to the dataset root.

    Returns:
        Tuple of (total sample count, class distribution mapping).
    """
    if not dataset_path.is_dir():
        # Single file — treat as one sample, no class structure
        if dataset_path.suffix.lower() in _MEDIA_EXTENSIONS:
            return 1, {dataset_path.parent.name: 1}
        return 0, {}

    class_distribution: dict[str, int] = {}
    subdirs = [p for p in dataset_path.iterdir() if p.is_dir()]

    if subdirs:
        # Subdirectory-per-class layout
        for subdir in subdirs:
            count = sum(
                1 for f in subdir.rglob("*")
                if f.is_file() and f.suffix.lower() in _MEDIA_EXTENSIONS
            )
            if count > 0:
                class_distribution[subdir.name] = count
    else:
        # Flat layout — all files belong to one implicit class
        count = sum(
            1 for f in dataset_path.iterdir()
            if f.is_file() and f.suffix.lower() in _MEDIA_EXTENSIONS
        )
        class_distribution[dataset_path.name] = count

    total = sum(class_distribution.values())
    return total, class_distribution
