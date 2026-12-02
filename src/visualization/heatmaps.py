"""Heatmap visualization: overlays and multi-model side-by-side comparison grids."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def create_heatmap_overlay(
    image: np.ndarray,
    anomaly_map: np.ndarray,
    alpha: float = 0.5,
    colormap: str = "jet",
) -> np.ndarray:
    """Blend a min-max normalized anomaly heatmap onto an RGB image."""
    if anomaly_map.max() > anomaly_map.min():
        norm_map = (anomaly_map - anomaly_map.min()) / (anomaly_map.max() - anomaly_map.min())
    else:
        norm_map = np.zeros_like(anomaly_map)

    heatmap = (plt.get_cmap(colormap)(norm_map)[:, :, :3] * 255).astype(np.uint8)

    h, w = anomaly_map.shape
    if image.shape[:2] != (h, w):
        image = np.array(Image.fromarray(image).resize((w, h)))

    return (alpha * heatmap + (1.0 - alpha) * image).astype(np.uint8)


def save_multi_model_heatmap_grid(
    image_path: str,
    gt_mask: np.ndarray,
    model_results: Dict[str, Tuple[np.ndarray, float, str]],
    save_path: str,
    title: str = "",
    alpha: float = 0.5,
    colormap: str = "jet",
) -> None:
    """Save side-by-side grid: Original | GT Mask | Model1 | Model2 | Model3."""
    image = np.array(Image.open(image_path).convert("RGB"))
    h, w = gt_mask.shape
    img_resized = np.array(Image.fromarray(image).resize((w, h)))

    ncols = 2 + len(model_results)
    fig, axes = plt.subplots(1, ncols, figsize=(4.2 * ncols, 4.5))

    axes[0].imshow(img_resized)
    axes[0].set_title("Original")
    axes[0].axis("off")

    axes[1].imshow(gt_mask, cmap="gray")
    axes[1].set_title("GT Mask")
    axes[1].axis("off")

    for idx, (m_name, (a_map, score, verdict)) in enumerate(model_results.items(), start=2):
        overlay = create_heatmap_overlay(image, a_map, alpha=alpha, colormap=colormap)
        axes[idx].imshow(overlay)
        axes[idx].set_title(f"{m_name}\nScore={score:.3f} ({verdict})")
        axes[idx].axis("off")

    if title:
        fig.suptitle(title, fontsize=12, fontweight="bold")
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
