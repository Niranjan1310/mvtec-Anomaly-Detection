"""Tests for dataset loading, shapes, and split correctness."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pathlib import Path

import pytest

from src.data.dataset import MVTecDataset
from src.data.splits import get_train_val_indices
from src.data.transforms import get_mask_transform, get_transforms


class TestSplits:
    """Test train/val split logic."""

    def test_no_overlap(self) -> None:
        """Train and val indices must not overlap."""
        train_idx, val_idx = get_train_val_indices(100, val_split=0.15, seed=42)
        assert len(set(train_idx) & set(val_idx)) == 0, "Train/val indices overlap!"

    def test_complete_coverage(self) -> None:
        """All indices must be covered."""
        train_idx, val_idx = get_train_val_indices(100, val_split=0.15, seed=42)
        all_idx = sorted(train_idx + val_idx)
        assert all_idx == list(range(100)), "Not all indices are covered!"

    def test_val_size(self) -> None:
        """Validation set should be approximately val_split fraction."""
        train_idx, val_idx = get_train_val_indices(100, val_split=0.15, seed=42)
        assert len(val_idx) == 15, f"Expected 15 val samples, got {len(val_idx)}"

    def test_deterministic(self) -> None:
        """Same seed should produce same split."""
        t1, v1 = get_train_val_indices(100, val_split=0.15, seed=42)
        t2, v2 = get_train_val_indices(100, val_split=0.15, seed=42)
        assert t1 == t2 and v1 == v2, "Split is not deterministic!"

    def test_different_seeds_differ(self) -> None:
        """Different seeds should produce different splits."""
        t1, v1 = get_train_val_indices(100, val_split=0.15, seed=42)
        t2, v2 = get_train_val_indices(100, val_split=0.15, seed=99)
        assert t1 != t2 or v1 != v2, "Different seeds produce same split!"


class TestMVTecDataset:
    """Test MVTecDataset shapes, split isolation, and good-only training."""

    DATA_DIR = Path("data/mvtec_ad")
    CATEGORY = "bottle"

    @pytest.mark.skipif(not (DATA_DIR / CATEGORY).exists(), reason="MVTec AD bottle dataset not present")
    def test_shapes_and_no_overlap(self) -> None:
        """Verify tensor shapes, zero overlap between splits, and good-only train."""
        base_train = MVTecDataset(str(self.DATA_DIR), self.CATEGORY, split="train")
        train_idx, val_idx = get_train_val_indices(len(base_train), val_split=0.15, seed=42)

        img_tf = get_transforms(image_size=256, is_train=False)
        mask_tf = get_mask_transform(image_size=256)

        train_ds = MVTecDataset(
            str(self.DATA_DIR), self.CATEGORY, split="train",
            transform=img_tf, mask_transform=mask_tf, train_indices=train_idx,
        )
        val_ds = MVTecDataset(
            str(self.DATA_DIR), self.CATEGORY, split="val",
            transform=img_tf, mask_transform=mask_tf, val_indices=val_idx,
        )
        test_ds = MVTecDataset(
            str(self.DATA_DIR), self.CATEGORY, split="test",
            transform=img_tf, mask_transform=mask_tf,
        )

        # Train and val must contain only good images
        assert all(lbl == 0 for lbl in train_ds.labels), "Train set contains non-good labels!"
        assert all(dt == "good" for dt in train_ds.defect_types), "Train set contains defective types!"
        assert all(lbl == 0 for lbl in val_ds.labels), "Val set contains non-good labels!"

        # No path overlap across train, val, and test
        train_paths = set(train_ds.image_paths)
        val_paths = set(val_ds.image_paths)
        test_paths = set(test_ds.image_paths)
        assert len(train_paths & val_paths) == 0, "Train and val overlap!"
        assert len(train_paths & test_paths) == 0, "Train and test overlap!"
        assert len(val_paths & test_paths) == 0, "Val and test overlap!"

        # Check sample shapes
        img, label, mask, path = train_ds[0]
        assert img.shape == (3, 256, 256), f"Unexpected train image shape: {img.shape}"
        assert mask.shape == (1, 256, 256), f"Unexpected train mask shape: {mask.shape}"
        assert label == 0
        assert mask.sum().item() == 0.0

        # Check defective test sample has non-empty mask
        def_idx = test_ds.labels.index(1)
        d_img, d_label, d_mask, _ = test_ds[def_idx]
        assert d_img.shape == (3, 256, 256)
        assert d_mask.shape == (1, 256, 256)
        assert d_label == 1
        assert d_mask.sum().item() > 0.0
