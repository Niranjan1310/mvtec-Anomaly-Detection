"""Tests for evaluation metrics."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from src.evaluation.metrics import (
    compute_image_auroc,
    compute_pixel_auroc,
    compute_pro_score,
    compute_threshold_metrics,
    find_best_f1_threshold,
)


class TestMetrics:
    """Test evaluation metrics with known inputs."""

    def test_perfect_auroc(self) -> None:
        """Perfect predictions should give AUROC = 1.0."""
        labels = np.array([0, 0, 0, 1, 1, 1])
        scores = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
        auroc = compute_image_auroc(labels, scores)
        assert auroc == 1.0, f"Expected AUROC 1.0, got {auroc}"

    def test_random_auroc(self) -> None:
        """Random predictions should give AUROC near 0.5."""
        np.random.seed(42)
        labels = np.random.randint(0, 2, 1000)
        scores = np.random.rand(1000)
        auroc = compute_image_auroc(labels, scores)
        assert 0.4 < auroc < 0.6, f"Expected AUROC ~0.5, got {auroc}"

    def test_perfect_pixel_auroc(self) -> None:
        """Perfect pixel predictions should give AUROC = 1.0."""
        masks = np.array([[[0, 0], [1, 1]]])
        maps = np.array([[[0.1, 0.1], [0.9, 0.9]]])
        auroc = compute_pixel_auroc(masks, maps)
        assert auroc == 1.0, f"Expected pixel AUROC 1.0, got {auroc}"

    def test_perfect_pro_score(self) -> None:
        """Perfect region separation should yield PRO score near 1.0."""
        masks = np.zeros((2, 16, 16), dtype=np.uint8)
        masks[0, 2:6, 2:6] = 1
        masks[1, 10:14, 10:14] = 1
        maps = np.random.uniform(0.0, 0.2, size=(2, 16, 16))
        maps[masks == 1] = 0.95
        pro = compute_pro_score(masks, maps, integration_limit=0.3)
        assert pro > 0.95, f"Expected PRO > 0.95 for perfect separation, got {pro}"

    def test_threshold_metrics_perfect(self) -> None:
        """Perfect threshold should give F1 = 1.0."""
        labels = np.array([0, 0, 0, 1, 1, 1])
        scores = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
        metrics = compute_threshold_metrics(labels, scores, threshold=0.5)
        assert metrics["f1"] == 1.0, f"Expected F1 1.0, got {metrics['f1']}"
        assert metrics["accuracy"] == 1.0
        assert metrics["precision"] == 1.0
        assert metrics["recall"] == 1.0

    def test_find_best_f1(self) -> None:
        """Oracle threshold should find best possible F1."""
        labels = np.array([0, 0, 0, 1, 1, 1])
        scores = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
        thresh, f1 = find_best_f1_threshold(labels, scores)
        assert f1 == 1.0, f"Expected best F1 1.0, got {f1}"
        assert 0.3 < thresh < 0.7, f"Threshold {thresh} not in expected range"
