"""Media utilities for frame extraction from images and videos."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

from src.config import settings

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv", ".webm"}


def extract_frames(path: str, sample_rate: Optional[int] = None) -> List[np.ndarray]:
    """Extract frames from an image or video file.

    For images (jpg, jpeg, png, bmp, tiff, webp): returns a single-element list
    containing the image as a BGR np.ndarray.

    For videos (mp4, avi, mov, mkv, etc.): samples every N-th frame where N is
    determined by ``sample_rate`` (or ``settings.frame_sample_rate`` if not provided).

    Args:
        path: Path to the media file.
        sample_rate: Sample every N-th frame from video. Defaults to
            ``settings.frame_sample_rate``.

    Returns:
        List of BGR frames as np.ndarray objects.

    Raises:
        ValueError: If the file extension is not supported or the file cannot be read.
    """
    if sample_rate is None:
        sample_rate = settings.frame_sample_rate

    ext = Path(path).suffix.lower()

    if ext in IMAGE_EXTENSIONS:
        img = cv2.imread(path)
        if img is None:
            raise ValueError(f"Could not read image file: {path}")
        return [img]

    if ext in VIDEO_EXTENSIONS:
        return _extract_video_frames(path, sample_rate)

    raise ValueError(
        f"Unsupported file extension '{ext}'. "
        f"Supported images: {IMAGE_EXTENSIONS}, videos: {VIDEO_EXTENSIONS}."
    )


def _extract_video_frames(path: str, sample_rate: int) -> List[np.ndarray]:
    """Read a video file and return every N-th frame."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {path}")

    frames: List[np.ndarray] = []
    frame_index = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_index % sample_rate == 0:
                frames.append(frame)
            frame_index += 1
    finally:
        cap.release()

    return frames
