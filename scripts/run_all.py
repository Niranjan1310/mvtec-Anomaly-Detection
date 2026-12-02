"""Run all models x categories: train/fit, evaluate, plots, and 3-model heatmaps."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from scripts.evaluate import evaluate_checkpoint
from src.config import load_config
from src.utils.device import get_device
from src.utils.seed import set_seed
from src.visualization.heatmaps import save_multi_model_heatmap_grid
from src.visualization.plots import plot_category_roc_comparison


def _generate_category_visuals(
    category: str,
    per_model_results: Dict[str, dict],
    per_model_details: Dict[str, dict],
    config: dict,
) -> None:
    """Generate overlaid ROC curves and 3-model side-by-side heatmaps (incl. failure cases)."""
    results_dir = config["project"]["results_dir"]
    plots_dir = Path(results_dir) / "plots"
    heatmaps_dir = Path(results_dir) / "heatmaps"
    plots_dir.mkdir(parents=True, exist_ok=True)
    heatmaps_dir.mkdir(parents=True, exist_ok=True)

    display_names = {
        "ae": "AE",
        "rd4ad": "RD4AD",
        "patchcore": "PatchCore (Ref)",
    }

    # Overlaid ROC comparison
    roc_curves = {}
    for m_key, disp in display_names.items():
        if m_key in per_model_details:
            roc_curves[disp] = (
                per_model_details[m_key]["labels"],
                per_model_details[m_key]["scores"],
                per_model_results[m_key]["image_auroc"],
            )
    if roc_curves:
        plot_category_roc_comparison(
            roc_curves,
            str(plots_dir / f"{category}_roc_comparison.png"),
            title=f"{category} — ROC Comparison",
        )

    # Need RD4AD (or first available model) details for sample indexing
    anchor_key = "rd4ad" if "rd4ad" in per_model_details else next(iter(per_model_details))
    anchor = per_model_details[anchor_key]
    labels = anchor["labels"]
    paths = anchor["paths"]
    masks = anchor["masks"]

    def _save_idx(idx: int, tag: str) -> None:
        model_map_dict: Dict[str, Tuple[np.ndarray, float, str]] = {}
        for m_key, disp in display_names.items():
            if m_key not in per_model_details:
                continue
            d = per_model_details[m_key]
            r = per_model_results[m_key]
            score = float(d["scores"][idx])
            verdict = "Defective" if score > r["threshold"] else "Normal"
            model_map_dict[disp] = (d["maps"][idx], score, verdict)

        defect_folder = Path(paths[idx]).parent.name
        fname = Path(paths[idx]).stem
        save_path = heatmaps_dir / f"{category}_{tag}_{defect_folder}_{fname}.png"
        save_multi_model_heatmap_grid(
            image_path=paths[idx],
            gt_mask=masks[idx],
            model_results=model_map_dict,
            save_path=str(save_path),
            title=f"{category} | {tag} ({defect_folder}/{fname})",
            alpha=config["visualization"]["heatmap_alpha"],
            colormap=config["visualization"]["colormap"],
        )

    # 1. Representative defective images across defect types (up to num_heatmap_samples)
    max_samples = config["visualization"]["num_heatmap_samples"]
    seen_types = set()
    saved_def = 0
    for idx in np.where(labels == 1)[0]:
        defect_folder = Path(paths[idx]).parent.name
        if defect_folder not in seen_types:
            _save_idx(int(idx), "defect")
            seen_types.add(defect_folder)
            saved_def += 1
        if saved_def >= max_samples:
            break

    # 2. Failure cases on anchor model (RD4AD preferred): Missed defect (FN) & False alarm (FP)
    anchor_thresh = per_model_results[anchor_key]["threshold"]
    anchor_preds = (anchor["scores"] > anchor_thresh).astype(int)

    fn_indices = np.where((labels == 1) & (anchor_preds == 0))[0]
    if len(fn_indices) > 0:
        worst_fn = int(fn_indices[np.argmin(anchor["scores"][fn_indices])])
        _save_idx(worst_fn, "FAIL_missed_defect")

    fp_indices = np.where((labels == 0) & (anchor_preds == 1))[0]
    if len(fp_indices) > 0:
        worst_fp = int(fp_indices[np.argmax(anchor["scores"][fp_indices])])
        _save_idx(worst_fp, "FAIL_false_alarm")


def main() -> None:
    """Run training/fitting and evaluation for all models and categories."""
    parser = argparse.ArgumentParser(description="Run all models across all categories")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--eval-only", action="store_true", help="Skip training and evaluate checkpoints")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["ae", "rd4ad", "patchcore"],
        choices=["ae", "rd4ad", "patchcore"],
        help="Models to run",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    set_seed(config["seed"])
    device = get_device()

    categories = config["data"]["categories"]
    models = args.models

    print("=" * 60)
    print("RUNNING ALL MODELS x CATEGORIES")
    print(f"Models:     {models} (patchcore = non-trained reference)")
    print(f"Categories: {categories}")
    print(f"Device:     {device}")
    print("=" * 60)

    total_start = time.time()

    if not args.eval_only:
        for model_name in models:
            for category in categories:
                print(f"\n{'=' * 60}")
                tag = " [Non-Trained Reference]" if model_name == "patchcore" else ""
                print(f"Step: {model_name}{tag} on {category}")
                print(f"{'=' * 60}")
                cmd = [
                    sys.executable,
                    "scripts/train.py",
                    "--model",
                    model_name,
                    "--category",
                    category,
                    "--config",
                    args.config,
                ]
                subprocess.run(cmd, check=True)

    # Evaluate and generate comparison visuals per category
    for category in categories:
        per_model_results = {}
        per_model_details = {}
        for model_name in models:
            ckpt = Path(config["project"]["checkpoint_dir"]) / model_name / category / "best.pt"
            if not ckpt.exists():
                print(f"Skipping evaluation for {model_name}/{category}: missing {ckpt}")
                continue
            print(f"\nEvaluating {model_name} on {category}...")
            res, det = evaluate_checkpoint(model_name, category, config, device)
            per_model_results[model_name] = res
            per_model_details[model_name] = det

        if per_model_details:
            _generate_category_visuals(category, per_model_results, per_model_details, config)

    total_time = time.time() - total_start
    print(f"\n{'=' * 60}")
    print(f"ALL DONE in {total_time / 60:.2f} minutes")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
