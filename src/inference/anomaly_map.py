"""Anomaly map generation, Gaussian smoothing, and batch inference dispatch."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter


def ae_anomaly_map(
    original: torch.Tensor,
    reconstruction: torch.Tensor,
    sigma: float = 4.0,
) -> np.ndarray:
    """Compute Gaussian-smoothed channel-mean squared error map for AE."""
    error_map = ((original - reconstruction) ** 2).mean(dim=1)
    maps = error_map.cpu().numpy()
    return np.stack([gaussian_filter(m, sigma=sigma) for m in maps])


def rd4ad_anomaly_map(
    teacher_features: List[torch.Tensor],
    student_features: List[torch.Tensor],
    image_size: int = 256,
    sigma: float = 4.0,
) -> np.ndarray:
    """Compute upsampled, summed multi-scale cosine distance map for RD4AD."""
    B = teacher_features[0].shape[0]
    total_map = torch.zeros(B, image_size, image_size)

    for t_feat, s_feat in zip(teacher_features, student_features):
        if t_feat.shape != s_feat.shape:
            s_feat = F.interpolate(
                s_feat, size=t_feat.shape[2:], mode="bilinear", align_corners=False
            )

        distance_map = 1.0 - F.cosine_similarity(t_feat, s_feat, dim=1)
        distance_map = F.interpolate(
            distance_map.unsqueeze(1),
            size=(image_size, image_size),
            mode="bilinear",
            align_corners=False,
        ).squeeze(1)
        total_map = total_map + distance_map.cpu()

    maps = total_map.numpy()
    return np.stack([gaussian_filter(m, sigma=sigma) for m in maps])


def compute_image_score(
    anomaly_map: np.ndarray,
    method: str = "max",
    topk: int = 100,
) -> np.ndarray:
    """Aggregate each [H, W] anomaly map into a scalar image score."""
    B = anomaly_map.shape[0]
    scores = np.zeros(B)

    for i in range(B):
        flat = anomaly_map[i].ravel()
        if method == "topk_mean":
            k = min(topk, len(flat))
            scores[i] = np.partition(flat, -k)[-k:].mean()
        else:
            scores[i] = flat.max()

    return scores


@torch.no_grad()
def infer_batch(
    model: nn.Module,
    images: torch.Tensor,
    model_name: str,
    image_size: int,
    sigma: float,
    score_method: str,
    topk: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run batch inference uniformly across AE, RD4AD, and PatchCore."""
    if model_name == "patchcore":
        return model.predict(images, score_method=score_method, topk=topk)

    if model_name == "ae":
        anomaly_map = ae_anomaly_map(images, model(images), sigma=sigma)
    elif model_name == "rd4ad":
        t_feats, s_feats = model(images)
        anomaly_map = rd4ad_anomaly_map(
            t_feats, s_feats, image_size=image_size, sigma=sigma
        )
    else:
        raise ValueError(f"Unknown model_name: {model_name}")

    scores = compute_image_score(anomaly_map, method=score_method, topk=topk)
    return scores, anomaly_map
