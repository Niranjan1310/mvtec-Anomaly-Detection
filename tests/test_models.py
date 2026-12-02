"""Tests for model forward-pass output shapes."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from src.models.autoencoder import ConvAutoencoder
from src.models.patchcore import PatchCore
from src.models.rd4ad import RD4AD


class TestAutoencoder:
    """Test ConvAutoencoder output shapes."""

    def test_forward_128(self) -> None:
        """AE should output same shape as input at 128x128."""
        model = ConvAutoencoder(image_size=128)
        x = torch.randn(2, 3, 128, 128)
        out = model(x)
        assert out.shape == x.shape, f"Expected {x.shape}, got {out.shape}"

    def test_forward_256(self) -> None:
        """AE should output same shape as input at 256x256."""
        model = ConvAutoencoder(image_size=256)
        x = torch.randn(2, 3, 256, 256)
        out = model(x)
        assert out.shape == x.shape, f"Expected {x.shape}, got {out.shape}"

    def test_encode_shape(self) -> None:
        """Encoder should produce expected latent shape."""
        model = ConvAutoencoder(image_size=128, latent_channels=128)
        x = torch.randn(2, 3, 128, 128)
        z = model.encode(x)
        assert z.shape == (2, 128, 4, 4), f"Expected (2, 128, 4, 4), got {z.shape}"


class TestRD4AD:
    """Test RD4AD output shapes and frozen teacher."""

    def test_forward_256(self) -> None:
        """RD4AD should output matching teacher/student feature lists at 256x256."""
        model = RD4AD(image_size=256)
        x = torch.randn(2, 3, 256, 256)
        teacher_feats, student_feats = model(x)

        assert len(teacher_feats) == 3, f"Expected 3 teacher features, got {len(teacher_feats)}"
        assert len(student_feats) == 3, f"Expected 3 student features, got {len(student_feats)}"

        for t, s in zip(teacher_feats, student_feats):
            assert t.shape == s.shape, f"Shape mismatch: {t.shape} vs {s.shape}"

    def test_teacher_stays_eval_in_train_mode(self) -> None:
        """Only bottleneck and student train; teacher stays frozen in eval mode."""
        model = RD4AD(image_size=256)
        model.train()
        assert not model.teacher.training, "Teacher switched out of eval mode!"
        assert model.bottleneck.training
        assert model.student.training
        for p in model.teacher.parameters():
            assert not p.requires_grad, "Teacher parameters should be frozen"


class TestPatchCore:
    """Test PatchCore feature extraction and predict shapes."""

    def test_predict_shapes(self) -> None:
        """PatchCore should return [B] scores and [B, H, W] anomaly maps."""
        model = PatchCore(image_size=256, coreset_sampling_ratio=0.1, num_neighbors=3)
        x = torch.randn(2, 3, 256, 256)
        patches = model._extract_features(x)
        assert patches.shape == (2, 32 * 32, 1536), f"Unexpected patch shape: {patches.shape}"
        model.memory_bank = patches[0, :32]
        scores, maps = model.predict(x)
        assert scores.shape == (2,)
        assert maps.shape == (2, 256, 256)
