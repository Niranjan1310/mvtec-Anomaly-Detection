"""Threshold selection on the validation set."""

from __future__ import annotations

from typing import Tuple

import numpy as np

from src.evaluation.metrics import find_best_f1_threshold


def select_validation_threshold(
    val_scores: np.ndarray,
    percentile: float = 95.0,
) -> float:
    """Select anomaly threshold from validation (normal-only) scores.

    Uses percentile of normal scores: anything above is anomalous.
    Since validation has only normal images, we set the threshold at a
    high percentile so very few normal images exceed it.

    Args:
        val_scores: Anomaly scores from validation set (all normal).
        percentile: Percentile of normal scores to use as threshold.

    Returns:
        Selected threshold.
    """
    threshold = float(np.percentile(val_scores, percentile))
    return threshold


def compute_oracle_threshold(
    labels: np.ndarray,
    scores: np.ndarray,
) -> Tuple[float, float]:
    """Compute the oracle (best possible) threshold and F1 on the test set.

    This is an upper bound and should be labeled as such.

    Args:
        labels: Test set binary labels.
        scores: Test set anomaly scores.

    Returns:
        Tuple of (oracle_threshold, oracle_f1).
    """
    return find_best_f1_threshold(labels, scores)
