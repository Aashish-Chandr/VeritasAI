"""FaceForensics++ dataset loader for deepfake detection training.

Expected directory structure after running scripts/prepare_data.py:

    data/
      train/
        real/   *.jpg  (frames from original videos)
        fake/   *.jpg  (frames from manipulated videos)
      val/
        real/   *.jpg
        fake/   *.jpg
      test/
        real/   *.jpg
        fake/   *.jpg

FF++ manipulation types supported: Deepfakes, Face2Face, FaceSwap,
NeuralTextures, FaceShifter (c23 / c40 compression).
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

# ImageNet stats
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_SIZE = 224


def _default_transform(bgr: np.ndarray, augment: bool = False) -> torch.Tensor:
    """Resize, optionally augment, normalise → CHW float tensor."""
    img = cv2.resize(bgr, (_SIZE, _SIZE))
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    if augment:
        # Horizontal flip
        if random.random() > 0.5:
            rgb = rgb[:, ::-1, :].copy()
        # Random brightness / contrast jitter
        alpha = random.uniform(0.8, 1.2)   # contrast
        beta  = random.uniform(-0.1, 0.1)  # brightness
        rgb = np.clip(alpha * rgb + beta, 0.0, 1.0)

    normalised = (rgb - _MEAN) / _STD
    return torch.from_numpy(normalised.transpose(2, 0, 1))  # CHW


class FaceForensicsDataset(Dataset):
    """Binary classification dataset: 0 = real, 1 = fake."""

    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        augment: bool = True,
        transform: Optional[Callable] = None,
        max_per_class: Optional[int] = None,
    ) -> None:
        self.root = Path(root) / split
        self.augment = augment and (split == "train")
        self.transform = transform

        real_dir = self.root / "real"
        fake_dir = self.root / "fake"

        if not real_dir.exists() or not fake_dir.exists():
            raise FileNotFoundError(
                f"Expected {real_dir} and {fake_dir}. "
                "Run scripts/prepare_data.py first."
            )

        real_files = sorted(real_dir.glob("*.jpg")) + sorted(real_dir.glob("*.png"))
        fake_files = sorted(fake_dir.glob("*.jpg")) + sorted(fake_dir.glob("*.png"))

        if max_per_class:
            real_files = real_files[:max_per_class]
            fake_files = fake_files[:max_per_class]

        self.samples: list[tuple[Path, int]] = (
            [(p, 0) for p in real_files] + [(p, 1) for p in fake_files]
        )
        random.shuffle(self.samples)

        print(f"[Dataset] {split}: {len(real_files)} real, {len(fake_files)} fake")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        path, label = self.samples[idx]
        bgr = cv2.imread(str(path))
        if bgr is None:
            # Fallback: return black frame
            bgr = np.zeros((_SIZE, _SIZE, 3), dtype=np.uint8)

        if self.transform:
            tensor = self.transform(bgr)
        else:
            tensor = _default_transform(bgr, augment=self.augment)

        return tensor, label


def make_loaders(
    data_root: str | Path,
    batch_size: int = 32,
    num_workers: int = 0,
    max_per_class: Optional[int] = None,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Return (train_loader, val_loader, test_loader)."""
    train_ds = FaceForensicsDataset(data_root, "train", augment=True,  max_per_class=max_per_class)
    val_ds   = FaceForensicsDataset(data_root, "val",   augment=False, max_per_class=max_per_class)
    test_ds  = FaceForensicsDataset(data_root, "test",  augment=False, max_per_class=max_per_class)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=num_workers, pin_memory=False)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=False)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=False)

    return train_loader, val_loader, test_loader
