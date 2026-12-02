"""Evaluation metrics: image AUROC, pixel AUROC, PRO, F1, accuracy, etc."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
from scipy.ndimage import label as connected_components
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_image_auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Compute image-level AUROC.

    Args:
        labels: Ground truth binary labels [N].
        scores: Anomaly scores [N].

    Returns:
        AUROC value.
    """
    if len(np.unique(labels)) < 2:
        return 0.0
    return float(roc_auc_score(labels, scores))


def compute_pixel_auroc(masks: np.ndarray, anomaly_maps: np.ndarray) -> float:
    """Compute pixel-level AUROC.

    Args:
        masks: Ground truth masks [N, H, W], binary.
        anomaly_maps: Predicted anomaly maps [N, H, W].

    Returns:
        Pixel AUROC value.
    """
    masks_flat = masks.flatten().astype(int)
    maps_flat = anomaly_maps.flatten()

    if len(np.unique(masks_flat)) < 2:
        return 0.0
    return float(roc_auc_score(masks_flat, maps_flat))


def compute_pro_score(
    masks: np.ndarray,
    anomaly_maps: np.ndarray,
    integration_limit: float = 0.3,
    num_thresholds: int = 200,
) -> float:
    """Compute Per-Region Overlap (PRO) score using connected defect regions.

    Extracts connected components in each ground-truth mask, computes mean
    per-region overlap (TPR per defect component) against false positive rate
    on normal pixels, and integrates the normalized area up to integration_limit.

    Args:
        masks: Ground truth masks [N, H, W], binary.
        anomaly_maps: Predicted anomaly maps [N, H, W].
        integration_limit: FPR integration limit (default 0.3).
        num_thresholds: Number of thresholds to evaluate.

    Returns:
        PRO score in [0, 1].
    """
    binary_masks = (masks > 0.5).astype(np.uint8)
    region_sorted_vals: List[np.ndarray] = []

    for i in range(binary_masks.shape[0]):
        if binary_masks[i].sum() == 0:
            continue
        labeled, num_components = connected_components(binary_masks[i])
        for comp_id in range(1, num_components + 1):
            vals = anomaly_maps[i][labeled == comp_id]
            if vals.size > 0:
                region_sorted_vals.append(np.sort(vals))

    bg_vals = np.sort(anomaly_maps[binary_masks == 0])
    if len(region_sorted_vals) == 0 or bg_vals.size == 0:
        return 0.0

    # Sample both linear thresholds and high-percentile thresholds to capture low-FPR curve
    lin_thresh = np.linspace(float(anomaly_maps.min()), float(anomaly_maps.max()), num_thresholds // 2)
    quant_thresh = np.quantile(bg_vals, np.linspace(1.0 - integration_limit, 1.0, num_thresholds // 2))
    thresholds = np.unique(np.concatenate([lin_thresh, quant_thresh]))

    num_bg = float(bg_vals.size)
    fprs: List[float] = []
    pros: List[float] = []

    for thresh in thresholds:
        fp = num_bg - float(np.searchsorted(bg_vals, thresh, side="left"))
        fpr = fp / num_bg
        if fpr > integration_limit:
            continue

        overlaps = [
            (r_vals.size - float(np.searchsorted(r_vals, thresh, side="left"))) / float(r_vals.size)
            for r_vals in region_sorted_vals
        ]
        fprs.append(fpr)
        pros.append(float(np.mean(overlaps)))

    if len(fprs) < 2:
        return 0.0

    order = np.argsort(fprs)
    fprs_arr = np.array(fprs)[order]
    pros_arr = np.array(pros)[order]

    # Anchor at integration_limit if highest sampled FPR < integration_limit
    if fprs_arr[-1] < integration_limit:
        fprs_arr = np.append(fprs_arr, integration_limit)
        pros_arr = np.append(pros_arr, pros_arr[-1])

    pro = auc(fprs_arr, pros_arr) / integration_limit
    return float(np.clip(pro, 0.0, 1.0))


def compute_threshold_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> Dict[str, object]:
    """Compute classification metrics at a given threshold.

    Args:
        labels: Ground truth binary labels [N].
        scores: Anomaly scores [N].
        threshold: Decision threshold.

    Returns:
        Dict with accuracy, precision, recall, f1, and confusion matrix.
    """
    preds = (scores > threshold).astype(int)

    metrics: Dict[str, object] = {
        "accuracy": float(accuracy_score(labels, preds)),
        "precision": float(precision_score(labels, preds, zero_division=0)),
        "recall": float(recall_score(labels, preds, zero_division=0)),
        "f1": float(f1_score(labels, preds, zero_division=0)),
    }

    cm = confusion_matrix(labels, preds, labels=[0, 1])
    metrics["confusion_matrix"] = cm.tolist()
    return metrics


def find_best_f1_threshold(
    labels: np.ndarray,
    scores: np.ndarray,
    num_thresholds: int = 1000,
) -> Tuple[float, float]:
    """Find the threshold that maximizes F1 score (oracle upper bound).

    Args:
        labels: Ground truth binary labels.
        scores: Anomaly scores.
        num_thresholds: Number of thresholds to search.

    Returns:
        Tuple of (best_threshold, best_f1).
    """
    thresholds = np.linspace(float(scores.min()), float(scores.max()), num_thresholds)
    best_f1 = 0.0
    best_thresh = float(thresholds[0])

    for thresh in thresholds:
        preds = (scores > thresh).astype(int)
        f1 = float(f1_score(labels, preds, zero_division=0))
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = float(thresh)

    return float(best_thresh), float(best_f1)
