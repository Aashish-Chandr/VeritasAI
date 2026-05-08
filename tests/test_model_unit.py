"""Unit tests for model factory and frame extraction.

Validates: Requirements 1.1, 1.3

Both cv2 and timm are optional heavy dependencies that may not be installed in
the test environment.  We inject lightweight stub modules into sys.modules
*before* importing the source modules so that the real packages are never
required.
"""

from __future__ import annotations

import sys
import types
from unittest.mock import MagicMock, patch

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# Lightweight stubs injected before any src.model.* import
# ---------------------------------------------------------------------------

def _ensure_cv2_stub() -> None:
    """Insert a minimal cv2 stub into sys.modules if cv2 is not installed."""
    if "cv2" not in sys.modules:
        stub = types.ModuleType("cv2")
        stub.imread = MagicMock(return_value=None)
        stub.VideoCapture = MagicMock()
        sys.modules["cv2"] = stub
    else:
        # Another test file may have injected a stub without imread/VideoCapture.
        # Ensure the required attributes exist on whatever stub is present.
        stub = sys.modules["cv2"]
        if not hasattr(stub, "imread"):
            stub.imread = MagicMock(return_value=None)
        if not hasattr(stub, "VideoCapture"):
            stub.VideoCapture = MagicMock()


def _ensure_timm_stub() -> None:
    """Insert a minimal timm stub into sys.modules if timm is not installed."""
    if "timm" not in sys.modules:
        stub = types.ModuleType("timm")
        stub.create_model = MagicMock(return_value=MagicMock())
        sys.modules["timm"] = stub


_ensure_cv2_stub()
_ensure_timm_stub()

# Now it is safe to import the source modules.
from src.model.factory import create_model  # noqa: E402
from src.model.media import extract_frames  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_frame(h: int = 4, w: int = 4) -> np.ndarray:
    """Return a small dummy BGR frame."""
    return np.zeros((h, w, 3), dtype=np.uint8)


def _make_video_capture(total_frames: int) -> MagicMock:
    """Build a mock cv2.VideoCapture that yields *total_frames* dummy frames."""
    cap = MagicMock()
    cap.isOpened.return_value = True
    dummy = _make_frame()
    read_returns = [(True, dummy)] * total_frames + [(False, None)]
    cap.read.side_effect = read_returns
    return cap


# ---------------------------------------------------------------------------
# Model factory tests
# ---------------------------------------------------------------------------

class TestCreateModel:
    """Tests for src.model.factory.create_model."""

    def test_supported_arch_vit(self):
        """create_model('vit_base_patch16_224') raises no error."""
        mock_module = MagicMock()
        with patch("src.model.factory.timm.create_model", return_value=mock_module) as mock_timm:
            result = create_model("vit_base_patch16_224")
            mock_timm.assert_called_once_with(
                "vit_base_patch16_224", pretrained=False, num_classes=2
            )
            assert result is mock_module

    def test_supported_arch_efficientnet(self):
        """create_model('efficientnetv2_s') raises no error."""
        mock_module = MagicMock()
        with patch("src.model.factory.timm.create_model", return_value=mock_module) as mock_timm:
            result = create_model("efficientnetv2_s")
            mock_timm.assert_called_once_with(
                "efficientnetv2_s", pretrained=False, num_classes=2
            )
            assert result is mock_module

    def test_unsupported_arch_resnet50_raises(self):
        """create_model('resnet50') raises ValueError."""
        with pytest.raises(ValueError, match="resnet50"):
            create_model("resnet50")

    def test_empty_arch_raises(self):
        """create_model('') raises ValueError."""
        with pytest.raises(ValueError):
            create_model("")


# ---------------------------------------------------------------------------
# Frame extraction tests
# ---------------------------------------------------------------------------

class TestExtractFrames:
    """Tests for src.model.media.extract_frames."""

    def test_image_returns_single_frame(self):
        """An image file returns a list of length 1."""
        dummy_frame = _make_frame()
        with patch("src.model.media.cv2.imread", return_value=dummy_frame):
            frames = extract_frames("test.jpg")
        assert len(frames) == 1
        assert np.array_equal(frames[0], dummy_frame)

    def test_video_10_frames_sample_rate_1_returns_10(self):
        """10-frame video with sample_rate=1 returns all 10 frames."""
        cap = _make_video_capture(10)
        with patch("src.model.media.cv2.VideoCapture", return_value=cap):
            frames = extract_frames("clip.mp4", sample_rate=1)
        assert len(frames) == 10

    def test_video_10_frames_sample_rate_2_returns_5(self):
        """10-frame video with sample_rate=2 returns frames 0,2,4,6,8 (5 frames)."""
        cap = _make_video_capture(10)
        with patch("src.model.media.cv2.VideoCapture", return_value=cap):
            frames = extract_frames("clip.mp4", sample_rate=2)
        assert len(frames) == 5

    def test_video_10_frames_sample_rate_5_returns_2(self):
        """10-frame video with sample_rate=5 returns frames 0,5 (2 frames)."""
        cap = _make_video_capture(10)
        with patch("src.model.media.cv2.VideoCapture", return_value=cap):
            frames = extract_frames("clip.mp4", sample_rate=5)
        assert len(frames) == 2

    def test_unsupported_extension_raises(self):
        """An unsupported file extension raises ValueError."""
        with pytest.raises(ValueError, match="Unsupported file extension"):
            extract_frames("document.pdf")
