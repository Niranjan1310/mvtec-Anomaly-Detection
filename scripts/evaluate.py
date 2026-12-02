"""Evaluation CLI: evaluate saved checkpoints, save plots, and update metrics.csv."""

from __future__ import annotations

import argparse
import os
import sys
from typing import Any, Dict, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import torch

from src.config import load_config
from src.data.dataset import create_dataloaders
from src.evaluation.evaluate import evaluate_model
from src.inference.predictor import load_trained_model
from src.utils.device import get_device
from src.utils.seed import set_seed
from src.visualization.plots import (
    plot_confusion_matrix,
    plot_roc_curve,
    plot_training_curves,
)


def update_metrics_csv(csv_path: str, row: Dict[str, Any]) -> pd.DataFrame:
    """Upsert a model/category row and recompute per-model MEAN summary rows."""
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        df = df[df["category"] != "MEAN"]
        df = df[~((df["model"] == row["model"]) & (df["category"] == row["category"]))]
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    else:
        df = pd.DataFrame([row])

    df = df.sort_values(["model", "category"]).reset_index(drop=True)

    numeric_cols = [
        c for c in df.columns if c not in ("model", "category", "reference_only")
    ]
    mean_rows = []
    for model_name, group in df.groupby("model", sort=False):
        mean_entry: Dict[str, Any] = {
            "model": model_name,
            "category": "MEAN",
            "reference_only": bool(group["reference_only"].iloc[0])
            if "reference_only" in group.columns
            else (model_name == "patchcore"),
        }
        for col in numeric_cols:
            mean_entry[col] = float(group[col].mean())
        mean_rows.append(mean_entry)

    out_df = pd.concat([df, pd.DataFrame(mean_rows)], ignore_index=True)
    out_df.to_csv(csv_path, index=False)
    return out_df


def evaluate_checkpoint(
    model_name: str,
    category: str,
    config: Dict[str, Any],
    device: torch.device,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Evaluate saved checkpoint/memory bank, persist threshold, and generate plots."""
    _, val_loader, test_loader = create_dataloaders(
        config, category, device, augment_train=False
    )

    ckpt_path = os.path.join(
        config["project"]["checkpoint_dir"], model_name, category, "best.pt"
    )
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    model, checkpoint = load_trained_model(model_name, ckpt_path, config, device)
    results, threshold, details = evaluate_model(
        model,
        test_loader,
        val_loader,
        model_name=model_name,
        config=config,
        device=device,
        return_details=True,
    )

    checkpoint["threshold"] = float(threshold)
    torch.save(checkpoint, ckpt_path)

    results_dir = config["project"]["results_dir"]
    plots_dir = os.path.join(results_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    plot_roc_curve(
        details["labels"],
        details["scores"],
        results["image_auroc"],
        os.path.join(plots_dir, f"{model_name}_{category}_roc.png"),
        title=f"{model_name.upper()} - {category} ROC",
    )
    plot_confusion_matrix(
        results["confusion_matrix"],
        os.path.join(plots_dir, f"{model_name}_{category}_cm.png"),
        title=f"{model_name.upper()} - {category} Confusion Matrix",
    )
    if "history" in checkpoint and checkpoint["history"].get("train_loss"):
        plot_training_curves(
            checkpoint["history"],
            os.path.join(plots_dir, f"{model_name}_{category}_training_curves.png"),
            title=f"{model_name.upper()} - {category}",
        )

    csv_path = os.path.join(results_dir, "metrics.csv")
    row = {
        "model": model_name,
        "category": category,
        "reference_only": (model_name == "patchcore"),
        **{k: v for k, v in results.items() if k != "confusion_matrix"},
    }
    update_metrics_csv(csv_path, row)
    return results, details


def main() -> None:
    """CLI entry point for checkpoint evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate trained models")
    parser.add_argument(
        "--model", type=str, required=True, choices=["ae", "rd4ad", "patchcore"]
    )
    parser.add_argument("--category", type=str, required=True)
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    set_seed(config["seed"])
    device = get_device()

    results, _ = evaluate_checkpoint(args.model, args.category, config, device)

    ref_tag = " [Non-Trained Reference]" if args.model == "patchcore" else ""
    print(f"\nResults for {args.model}{ref_tag} on {args.category}:")
    print(f"  Image AUROC:        {results['image_auroc']:.4f}")
    print(f"  Image AUROC (topK): {results['image_auroc_topk']:.4f}")
    print(f"  Pixel AUROC:        {results['pixel_auroc']:.4f}")
    print(f"  PRO Score:          {results['pro_score']:.4f}")
    print(f"  Val Threshold:      {results['threshold']:.6f}")
    print(f"  Accuracy:           {results['accuracy']:.4f}")
    print(f"  Precision:          {results['precision']:.4f}")
    print(f"  Recall:             {results['recall']:.4f}")
    print(f"  F1 (Val Thresh):    {results['f1']:.4f}")
    print(f"  Oracle F1 (Bound):  {results['oracle_f1']:.4f}")
    print(f"  Confusion Matrix:   {results['confusion_matrix']}")
    print(f"  Speed:              {results['ms_per_image']:.2f} ms/image")
    print(f"  Model Size:         {results['model_size_mb']:.2f} MB")


if __name__ == "__main__":
    main()
