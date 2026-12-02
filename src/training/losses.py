"""Loss functions: MSE + optional SSIM for AE, multi-scale cosine loss for RD4AD."""

from __future__ import annotations

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F


class SSIMLoss(nn.Module):
    """Structural Similarity loss (1 - SSIM)."""

    def __init__(self, window_size: int = 11) -> None:
        super().__init__()
        self.window_size = window_size
        self.C1 = 0.01 ** 2
        self.C2 = 0.03 ** 2

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute 1 - mean SSIM across spatial locations and channels."""
        pad = self.window_size // 2
        mu_pred = F.avg_pool2d(pred, self.window_size, stride=1, padding=pad)
        mu_target = F.avg_pool2d(target, self.window_size, stride=1, padding=pad)

        mu_pred_sq = mu_pred ** 2
        mu_target_sq = mu_target ** 2
        mu_cross = mu_pred * mu_target

        sigma_pred_sq = F.avg_pool2d(pred ** 2, self.window_size, stride=1, padding=pad) - mu_pred_sq
        sigma_target_sq = F.avg_pool2d(target ** 2, self.window_size, stride=1, padding=pad) - mu_target_sq
        sigma_cross = F.avg_pool2d(pred * target, self.window_size, stride=1, padding=pad) - mu_cross

        ssim = ((2 * mu_cross + self.C1) * (2 * sigma_cross + self.C2)) / (
            (mu_pred_sq + mu_target_sq + self.C1) * (sigma_pred_sq + sigma_target_sq + self.C2)
        )
        return 1.0 - ssim.mean()


class CombinedAELoss(nn.Module):
    """MSE loss with optional SSIM weighting for autoencoder reconstruction."""

    def __init__(self, use_ssim: bool = False, ssim_weight: float = 0.5) -> None:
        super().__init__()
        self.use_ssim = use_ssim
        self.ssim_weight = ssim_weight
        self.ssim = SSIMLoss() if use_ssim else None

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute weighted MSE (+ optional SSIM) reconstruction loss."""
        loss = F.mse_loss(pred, target)
        if self.use_ssim and self.ssim is not None:
            loss = (1.0 - self.ssim_weight) * loss + self.ssim_weight * self.ssim(pred, target)
        return loss


class MultiScaleCosineLoss(nn.Module):
    """Multi-scale cosine distance loss for Reverse Distillation."""

    def forward(
        self,
        teacher_features: List[torch.Tensor],
        student_features: List[torch.Tensor],
    ) -> torch.Tensor:
        """Sum mean(1 - cosine_similarity) across teacher/student feature scales."""
        total_loss = torch.tensor(0.0, device=teacher_features[0].device)

        for t_feat, s_feat in zip(teacher_features, student_features):
            if t_feat.shape != s_feat.shape:
                s_feat = F.interpolate(
                    s_feat, size=t_feat.shape[2:], mode="bilinear", align_corners=False
                )

            B, C = t_feat.shape[:2]
            cos_sim = F.cosine_similarity(
                t_feat.reshape(B, C, -1), s_feat.reshape(B, C, -1), dim=1
            )
            total_loss = total_loss + (1.0 - cos_sim).mean()

        return total_loss
