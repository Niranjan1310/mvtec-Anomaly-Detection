"""Visualization: loss curves, ROC curves, confusion matrices."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import roc_curve


def plot_training_curves(
    history: Dict[str, list],
    save_path: str,
    title: str = "Training Curves",
) -> None:
    """Plot loss curves and learning rate.

    Args:
        history: Training history dict with 'train_loss', 'val_loss', 'lr'.
        save_path: Path to save the figure.
        title: Figure title.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history["train_loss"], label="Train Loss", linewidth=1.5)
    axes[0].plot(history["val_loss"], label="Val Loss", linewidth=1.5)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title(f"{title} - Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(history["lr"], color="green", linewidth=1.5)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Learning Rate")
    axes[1].set_title(f"{title} - Learning Rate")
    axes[1].grid(True, alpha=0.3)
    if all(lr > 0 for lr in history["lr"]):
        axes[1].set_yscale("log")

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_roc_curve(
    labels: np.ndarray,
    scores: np.ndarray,
    auroc: float,
    save_path: str,
    title: str = "ROC Curve",
) -> None:
    """Plot ROC curve for a single model.

    Args:
        labels: Binary labels [N].
        scores: Anomaly scores [N].
        auroc: Pre-computed AUROC value.
        save_path: Path to save the figure.
        title: Figure title.
    """
    fpr, tpr, _ = roc_curve(labels, scores)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(fpr, tpr, linewidth=2, label=f"AUROC = {auroc:.4f}")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.5)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_category_roc_comparison(
    model_curves: Dict[str, Tuple[np.ndarray, np.ndarray, float]],
    save_path: str,
    title: str = "Model ROC Comparison",
) -> None:
    """Plot overlaid ROC curves for multiple models on one category.

    Args:
        model_curves: Mapping from model label to (labels, scores, auroc).
        save_path: Path to save the figure.
        title: Plot title.
    """
    fig, ax = plt.subplots(figsize=(6, 6))
    for label_name, (y_true, y_score, auroc) in model_curves.items():
        fpr, tpr, _ = roc_curve(y_true, y_score)
        ax.plot(fpr, tpr, linewidth=2, label=f"{label_name} (AUROC={auroc:.4f})")

    ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.5)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_confusion_matrix(
    cm: list,
    save_path: str,
    title: str = "Confusion Matrix",
) -> None:
    """Plot confusion matrix heatmap.

    Args:
        cm: 2x2 confusion matrix as nested list.
        save_path: Path to save the figure.
        title: Figure title.
    """
    fig, ax = plt.subplots(figsize=(5, 4))
    cm_array = np.array(cm)
    sns.heatmap(
        cm_array,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Normal", "Defective"],
        yticklabels=["Normal", "Defective"],
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
