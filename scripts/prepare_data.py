"""Prepare FaceForensics++ dataset for training.

After downloading FF++ with their official script, you'll have:

    FaceForensics++/
      original_sequences/
        youtube/
          c23/videos/*.mp4   ← REAL videos
      manipulated_sequences/
        Deepfakes/c23/videos/*.mp4
        Face2Face/c23/videos/*.mp4
        FaceSwap/c23/videos/*.mp4
        NeuralTextures/c23/videos/*.mp4

This script:
  1. Extracts frames from real and fake videos.
  2. Splits into train/val/test (70/15/15).
  3. Saves frames as JPEGs under data/train|val|test/real|fake/.

Usage:
    python scripts/prepare_data.py \\
        --ff-root /path/to/FaceForensics++ \\
        --out-root data/ \\
        --frames-per-video 10 \\
        --compression c23
"""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

import cv2


MANIPULATIONS = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]
SPLITS = {"train": 0.70, "val": 0.15, "test": 0.15}


def extract_frames(video_path: Path, out_dir: Path, n_frames: int, prefix: str) -> int:
    """Extract n_frames evenly spaced frames from video_path into out_dir."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"  [WARN] Cannot open {video_path.name}")
        return 0

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return 0

    indices = sorted(set(int(i * total / n_frames) for i in range(n_frames)))
    saved = 0
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            continue
        out_path = out_dir / f"{prefix}_f{idx:05d}.jpg"
        cv2.imwrite(str(out_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        saved += 1

    cap.release()
    return saved


def collect_videos(ff_root: Path, compression: str) -> tuple[list[Path], list[Path]]:
    """Return (real_videos, fake_videos)."""
    real_dir = ff_root / "original_sequences" / "youtube" / compression / "videos"
    real_videos = sorted(real_dir.glob("*.mp4")) if real_dir.exists() else []

    fake_videos: list[Path] = []
    for manip in MANIPULATIONS:
        fake_dir = ff_root / "manipulated_sequences" / manip / compression / "videos"
        if fake_dir.exists():
            fake_videos.extend(sorted(fake_dir.glob("*.mp4")))

    print(f"Found {len(real_videos)} real videos, {len(fake_videos)} fake videos")
    return real_videos, fake_videos


def split_videos(videos: list[Path]) -> dict[str, list[Path]]:
    """Shuffle and split into train/val/test."""
    vids = videos.copy()
    random.shuffle(vids)
    n = len(vids)
    n_train = int(n * SPLITS["train"])
    n_val   = int(n * SPLITS["val"])
    return {
        "train": vids[:n_train],
        "val":   vids[n_train:n_train + n_val],
        "test":  vids[n_train + n_val:],
    }


def prepare(ff_root: str, out_root: str, frames_per_video: int, compression: str) -> None:
    ff = Path(ff_root)
    out = Path(out_root)

    if not ff.exists():
        raise FileNotFoundError(f"FF++ root not found: {ff}")

    real_videos, fake_videos = collect_videos(ff, compression)

    if not real_videos:
        raise FileNotFoundError(
            f"No real videos found under {ff}/original_sequences/youtube/{compression}/videos/\n"
            "Make sure you downloaded FF++ with the official script:\n"
            "  python download_FaceForensics.py /path/to/output -d all -c c23 -t videos"
        )

    real_splits = split_videos(real_videos)
    fake_splits = split_videos(fake_videos)

    total_frames = 0
    for split in ("train", "val", "test"):
        for label, vids in [("real", real_splits[split]), ("fake", fake_splits[split])]:
            dest = out / split / label
            dest.mkdir(parents=True, exist_ok=True)
            print(f"\n[{split}/{label}] Processing {len(vids)} videos...")
            for vid in vids:
                prefix = vid.stem
                n = extract_frames(vid, dest, frames_per_video, prefix)
                total_frames += n

    print(f"\n✓ Done. Total frames extracted: {total_frames}")
    print(f"  Output: {out.resolve()}")
    print("\nNow run training:")
    print(f"  python -m src.training.train --data-root {out} --arch efficientnetv2_s --epochs 20")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Prepare FaceForensics++ frames for training")
    p.add_argument("--ff-root",           required=True, help="Path to FaceForensics++ root directory")
    p.add_argument("--out-root",          default="data", help="Output directory for prepared frames")
    p.add_argument("--frames-per-video",  type=int, default=10, help="Frames to extract per video")
    p.add_argument("--compression",       default="c23", choices=["c23", "c40", "raw"])
    p.add_argument("--seed",              type=int, default=42)
    args = p.parse_args()

    random.seed(args.seed)
    prepare(args.ff_root, args.out_root, args.frames_per_video, args.compression)
