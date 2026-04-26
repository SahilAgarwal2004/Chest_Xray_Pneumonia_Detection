"""
dataset.py — Chest X-ray dataset loader for LFTT
=================================================
Supports:
  - Kaggle Chest X-ray Pneumonia folder structure (train/val/test)
  - Grayscale loading (converts to 1ch or broadcasts to 3ch)
  - Albumentations augmentation pipeline
  - CLAHE contrast enhancement
  - Optional balanced class sampler (for imbalanced data)
  - Standard train/val/test DataLoader factory

Fixes applied vs original:
  [F1] GaussNoise: old albumentations API uses `var_limit`, not `std_range`.
       Added runtime version check with fallback for both old and new APIs.
  [F2] Affine: old API uses ShiftScaleRotate. Added compat shim.
  [F3] CoarseDropout: old API uses max_holes/max_height/max_width.
       Added compat shim for both old and new APIs.
  [F4] All compat shims use a single albumentations version check at import
       time so the decision is made once, not per-call.
"""

import os
import cv2
import numpy as np
from pathlib import Path
from typing import Optional, Tuple

import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

# ---------------------------------------------------------------------------
# Albumentations import + version detection
# ---------------------------------------------------------------------------
try:
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    import albumentations  # for version check
    _albu_version = tuple(int(x) for x in albumentations.__version__.split('.')[:2])
    ALBUMENTATIONS_OK = True
    # New API (dict-style range params) was introduced in 1.4.x
    _ALBU_NEW_API = _albu_version >= (1, 4)
except ImportError:
    ALBUMENTATIONS_OK = False
    _ALBU_NEW_API = False
    print("WARNING: albumentations not found. Install with: pip install albumentations")

from PIL import Image
import torchvision.transforms as T
import torchvision.transforms.functional as TF


# ---------------------------------------------------------------------------
# Dataset class
# ---------------------------------------------------------------------------
class ChestXrayDataset(Dataset):
    """
    Binary chest X-ray dataset.
    Folder structure expected:
        root/
            NORMAL/     (class 0)
            PNEUMONIA/  (class 1)

    Args:
        root_dir:    path to split folder (train, val, or test)
        transform:   albumentations Compose object (or None for torchvision)
        in_channels: 1 for grayscale, 3 for RGB
        use_clahe:   apply CLAHE before other transforms
        clahe_clip:  CLAHE clip limit (default 2.0)
    """
    CLASS_NAMES = ['NORMAL', 'PNEUMONIA']

    def __init__(
        self,
        root_dir: str,
        transform=None,
        in_channels: int = 1,
        use_clahe: bool = True,
        clahe_clip: float = 2.0,
    ):
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.in_channels = in_channels
        self.use_clahe = use_clahe
        self.clahe_clip = clahe_clip
        # NOTE: cv2.CLAHE objects cannot be pickled, so we do NOT create one
        # here. Instead we create it lazily per-worker in _load_image via a
        # thread-local/instance cache (_clahe_obj). This avoids the
        # "cannot pickle 'cv2.CLAHE' object" error raised by DataLoader's
        # multiprocessing workers.
        self._clahe_obj = None

        self.samples = []  # list of (path, label)
        self.class_counts = [0, 0]

        for label, cls_name in enumerate(self.CLASS_NAMES):
            cls_dir = self.root_dir / cls_name
            if not cls_dir.exists():
                print(f"WARNING: {cls_dir} does not exist — skipping.")
                continue
            for fpath in cls_dir.iterdir():
                if fpath.suffix.lower() in ('.jpeg', '.jpg', '.png'):
                    self.samples.append((str(fpath), label))
                    self.class_counts[label] += 1

        print(f"[{root_dir}] NORMAL: {self.class_counts[0]}, "
              f"PNEUMONIA: {self.class_counts[1]}, "
              f"Total: {len(self.samples)}")

    def __len__(self):
        return len(self.samples)

    def _load_image(self, path: str) -> np.ndarray:
        """Load as grayscale numpy array (H, W)."""
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            # Fallback to PIL
            img = np.array(Image.open(path).convert('L'))
        if self.use_clahe:
            # Lazily create CLAHE per worker — cv2.CLAHE can't be pickled so
            # we must not store it in __init__ (would break DataLoader workers).
            if self._clahe_obj is None:
                self._clahe_obj = cv2.createCLAHE(
                    clipLimit=self.clahe_clip, tileGridSize=(8, 8)
                )
            img = self._clahe_obj.apply(img)
        return img  # (H, W), uint8

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = self._load_image(path)  # (H, W), uint8 in [0,255]

        if self.transform is not None and ALBUMENTATIONS_OK:
            # Albumentations expects HWC
            img_3ch = np.stack([img, img, img], axis=-1)  # (H, W, 3)
            augmented = self.transform(image=img_3ch)
            img_t = augmented['image']  # (3, H, W) float tensor from ToTensorV2

            if self.in_channels == 1:
                img_t = img_t[:1, :, :]  # keep only one channel
        else:
            # Fallback: basic resize + normalize using torchvision
            pil = Image.fromarray(img)
            pil = pil.resize((224, 224), Image.BILINEAR)
            img_arr = np.array(pil, dtype=np.float32) / 255.0
            img_t = torch.tensor(img_arr).unsqueeze(0)  # (1, H, W)
            if self.in_channels == 3:
                img_t = img_t.expand(3, -1, -1)

        return img_t, torch.tensor(label, dtype=torch.long)

    def get_class_weights(self):
        """Per-sample weights for WeightedRandomSampler (inverse frequency)."""
        total = len(self.samples)
        class_w = [total / (2 * c) if c > 0 else 0 for c in self.class_counts]
        weights = [class_w[label] for _, label in self.samples]
        return weights


# ---------------------------------------------------------------------------
# Albumentations compat helpers
# [F1] GaussNoise compat
# [F2] Affine compat
# [F3] CoarseDropout compat
# ---------------------------------------------------------------------------
def _make_gauss_noise():
    """[F1] GaussNoise: std_range (>=1.4) vs var_limit (<1.4)."""
    if _ALBU_NEW_API:
        return A.GaussNoise(std_range=(0.02, 0.08), p=0.3)
    else:
        # var_limit = std² → (0.02², 0.08²) ≈ (0.0004, 0.0064)
        # albumentations <1.4 normalises pixel values to [0,255] internally
        # so we scale accordingly: std 0.02–0.08 of unit range = 5–20 of 255 range
        return A.GaussNoise(var_limit=(25.0, 400.0), p=0.3)


def _make_affine():
    """[F2] Affine: A.Affine (>=1.1) vs ShiftScaleRotate (<1.1)."""
    if _albu_version >= (1, 1):
        return A.Affine(
            translate_percent=0.05,
            scale=(0.95, 1.05),
            rotate=(-10, 10),
            p=0.5,
        )
    else:
        return A.ShiftScaleRotate(
            shift_limit=0.05,
            scale_limit=0.05,
            rotate_limit=10,
            p=0.5,
        )


def _make_coarse_dropout():
    """[F3] CoarseDropout: range-dict API (>=1.4) vs scalar API (<1.4)."""
    if _ALBU_NEW_API:
        return A.CoarseDropout(
            num_holes_range=(1, 4),
            hole_height_range=(8, 32),
            hole_width_range=(8, 32),
            fill=0,
            p=0.3,
        )
    else:
        return A.CoarseDropout(
            max_holes=4,
            max_height=32,
            max_width=32,
            min_holes=1,
            min_height=8,
            min_width=8,
            fill_value=0,
            p=0.3,
        )


# ---------------------------------------------------------------------------
# Albumentations Transforms
# ---------------------------------------------------------------------------
def get_train_transforms(img_size: int = 224, use_clahe: bool = False):
    """
    Strong augmentation for training. CLAHE is handled separately in dataset
    if use_clahe=True there, so here we add further color/geometric aug.
    """
    return A.Compose([
        A.Resize(img_size, img_size),
        # Geometric
        A.HorizontalFlip(p=0.5),
        _make_affine(),                                     # [F2] compat
        A.ElasticTransform(alpha=60, sigma=10, p=0.3),
        A.GridDistortion(p=0.2),
        # Intensity / contrast
        A.RandomBrightnessContrast(brightness_limit=0.3,
                                   contrast_limit=0.3, p=0.6),
        A.GaussianBlur(blur_limit=(3, 5), p=0.2),
        _make_gauss_noise(),                                # [F1] compat
        A.Sharpen(alpha=(0.1, 0.3), p=0.2),
        # Occlusion simulation
        _make_coarse_dropout(),                             # [F3] compat
        # Normalize to [-1, 1] range (mean 0.5, std 0.5 for grayscale)
        A.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
        ToTensorV2(),
    ])


def get_val_transforms(img_size: int = 224):
    """Deterministic transforms for validation and test."""
    return A.Compose([
        A.Resize(img_size, img_size),
        A.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
        ToTensorV2(),
    ])


# ---------------------------------------------------------------------------
# DataLoader factory
# ---------------------------------------------------------------------------
def get_dataloaders(
    data_dir: str,
    img_size: int = 224,
    batch_size: int = 32,
    num_workers: int = 4,
    in_channels: int = 1,
    use_clahe: bool = True,
    use_balanced_sampler: bool = True,
    pin_memory: bool = torch.cuda.is_available(),
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create train, val, test DataLoaders for the Kaggle Chest X-ray structure.

    Args:
        data_dir: root dataset dir containing train/val/test sub-folders
        img_size: spatial size (default 224)
        batch_size: samples per batch
        num_workers: worker processes for loading
        in_channels: 1 (grayscale) or 3 (RGB)
        use_clahe: apply CLAHE during loading
        use_balanced_sampler: use WeightedRandomSampler for train
        pin_memory: pin CPU memory for faster GPU transfer

    Returns:
        (train_loader, val_loader, test_loader)
    """
    train_dir = os.path.join(data_dir, 'train')
    val_dir   = os.path.join(data_dir, 'val')
    test_dir  = os.path.join(data_dir, 'test')

    train_tf = get_train_transforms(img_size)
    val_tf   = get_val_transforms(img_size)

    train_ds = ChestXrayDataset(train_dir, transform=train_tf,
                                in_channels=in_channels, use_clahe=use_clahe)
    val_ds   = ChestXrayDataset(val_dir,   transform=val_tf,
                                in_channels=in_channels, use_clahe=use_clahe)
    test_ds  = ChestXrayDataset(test_dir,  transform=val_tf,
                                in_channels=in_channels, use_clahe=use_clahe)

    # Balanced sampler for training
    if use_balanced_sampler:
        weights = train_ds.get_class_weights()
        sampler = WeightedRandomSampler(
            weights=torch.tensor(weights, dtype=torch.float),
            num_samples=len(weights),
            replacement=True
        )
        train_shuffle = False
    else:
        sampler = None
        train_shuffle = True

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, sampler=sampler,
        shuffle=train_shuffle, num_workers=num_workers,
        pin_memory=pin_memory, drop_last=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory
    )

    return train_loader, val_loader, test_loader


# ---------------------------------------------------------------------------
# Quick test
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    import sys
    if len(sys.argv) < 2:
        print("Usage: python dataset.py <data_dir>")
        sys.exit(0)

    train_l, val_l, test_l = get_dataloaders(
        sys.argv[1], batch_size=8, num_workers=0, use_balanced_sampler=False
    )
    imgs, labels = next(iter(train_l))
    print(f"Batch shape: {imgs.shape}, Labels: {labels}")
    print(f"Val batches: {len(val_l)}, Test batches: {len(test_l)}")