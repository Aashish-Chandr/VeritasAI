"""Bootstrap training data from the real videos you already have.

Since fake videos haven't downloaded yet, this script:
1. Extracts frames from the 105 real videos → data/prepared/train|val|test/real/
2. Creates synthetic 'fake' frames by applying heavy augmentations
   (color jitter, blur, compression artifacts, face-region noise)
   This is NOT as good as real deepfake data but lets you train immediately.

Usage:
    python scripts/bootstrap_data.py
"""

from __future__ import annotations

import random
import shutil
from pathlib import Path

import cv2
import numpy as np

FF_REAL = Path("data/FaceForensics/original_sequences/youtube/c23/videos")
OUT     = Path("data/prepared")
FRAMES  = 12   # frames per video
SEED    = 42

random.seed(SEED)
np.random.seed(SEED)


def extract_frames(video_path: Path, n: int) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return []
    indices = sorted(set(int(i * total / n) for i in range(n)))
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            frames.append(frame)
    cap.release()
    return frames


def make_fake(frame: np.ndarray) -> np.ndarray:
    """Apply heavy augmentations to simulate deepfake artifacts."""
    img = frame.copy().astype(np.float32)

    # 1. Color channel shift (deepfakes often have color inconsistencies)
    for c in range(3):
        img[:, :, c] = np.clip(img[:, :, c] * random.uniform(0.7, 1.3) + random.uniform(-20, 20), 0, 255)

    # 2. Gaussian blur (blending artifacts)
    k = random.choice([3, 5, 7])
    img = cv2.GaussianBlur(img.astype(np.uint8), (k, k), 0).astype(np.float32)

    # 3. JPEG compression artifacts
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), random.randint(40, 70)]
    _, enc = cv2.imencode('.jpg', img.astype(np.uint8), encode_param)
    img = cv2.imdecode(enc, cv2.IMREAD_COLOR).astype(np.float32)

    # 4. Add noise in face region (center crop)
    h, w = img.shape[:2]
    cx, cy = w // 2, h // 2
    rx, ry = w // 4, h // 4
    noise = np.random.normal(0, random.uniform(5, 20), (ry * 2, rx * 2, 3))
    img[cy-ry:cy+ry, cx-rx:cx+rx] = np.clip(
        img[cy-ry:cy+ry, cx-rx:cx+rx] + noise, 0, 255
    )

    # 5. Slight geometric warp
    pts1 = np.float32([[0, 0], [w, 0], [0, h]])
    pts2 = np.float32([
        [random.uniform(-5, 5), random.uniform(-5, 5)],
        [w + random.uniform(-5, 5), random.uniform(-5, 5)],
        [random.uniform(-5, 5), h + random.uniform(-5, 5)],
    ])
    M = cv2.getAffineTransform(pts1, pts2)
    img = cv2.warpAffine(img.astype(np.uint8), M, (w, h)).astype(np.float32)

    return img.astype(np.uint8)


def main():
    videos = sorted(FF_REAL.glob("*.mp4"))
    if not videos:
        print(f"No videos found in {FF_REAL}")
        return

    print(f"Found {len(videos)} real videos")

    # Split 70/15/15
    random.shuffle(videos)
    n = len(videos)
    splits = {
        "train": videos[:int(n * 0.70)],
        "val":   videos[int(n * 0.70):int(n * 0.85)],
        "test":  videos[int(n * 0.85):],
    }

    total_real = total_fake = 0

    for split, vids in splits.items():
        real_dir = OUT / split / "real"
        fake_dir = OUT / split / "fake"
        real_dir.mkdir(parents=True, exist_ok=True)
        fake_dir.mkdir(parents=True, exist_ok=True)

        for vid in vids:
            frames = extract_frames(vid, FRAMES)
            for i, frame in enumerate(frames):
                stem = f"{vid.stem}_f{i:03d}"
                # Save real frame
                cv2.imwrite(str(real_dir / f"{stem}.jpg"), frame,
                            [cv2.IMWRITE_JPEG_QUALITY, 95])
                total_real += 1
                # Save synthetic fake frame
                fake_frame = make_fake(frame)
                cv2.imwrite(str(fake_dir / f"{stem}_fake.jpg"), fake_frame,
                            [cv2.IMWRITE_JPEG_QUALITY, 95])
                total_fake += 1

        real_count = len(list(real_dir.glob("*.jpg")))
        fake_count = len(list(fake_dir.glob("*.jpg")))
        print(f"  {split}: {real_count} real, {fake_count} fake")

    print(f"\nDone! Total: {total_real} real, {total_fake} fake frames")
    print("\nNow run training:")
    print("  python -m src.training.train --data-root data/prepared --arch efficientnetv2_s --epochs 10 --batch-size 8")


if __name__ == "__main__":
    main()
