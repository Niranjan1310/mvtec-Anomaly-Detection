"""Run evaluation for a model on a category, returning a metrics dict."""

from __future__ import annotations

import time
from typing import Any, Dict, Tuple, Union

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.evaluation.metrics import (
    compute_image_auroc,
    compute_pixel_auroc,
    compute_pro_score,
    compute_threshold_metrics,
)
from src.evaluation.thresholds import compute_oracle_threshold, select_validation_threshold
from src.inference.anomaly_map import compute_image_score, infer_batch


def evaluate_model(
    model: torch.nn.Module,
    test_loader: DataLoader,
    val_loader: DataLoader,
    model_name: str,
    config: Dict[str, Any],
    device: torch.device,
    return_details: bool = False,
) -> Union[Tuple[Dict[str, Any], float], Tuple[Dict[str, Any], float, Dict[str, Any]]]:
    """Evaluate a model on a category's test set using a validation-selected threshold."""
    model.eval()
    model.to(device)

    image_size = config["data"]["image_size"]
    cfg_key = "autoencoder" if model_name == "ae" else model_name
    model_config = config.get(cfg_key, {})
    sigma = model_config.get("gaussian_sigma", 4.0)
    score_method = model_config.get("score_method", "max")
    topk = model_config.get("topk", 100)

    # Validation split contains normal images only — used exclusively for thresholding
    val_scores = []
    with torch.no_grad():
        for batch in val_loader:
            images = batch[0].to(device)
            scores, _ = infer_batch(
                model, images, model_name, image_size, sigma, score_method, topk
            )
            val_scores.extend(scores.tolist())

    val_scores_arr = np.array(val_scores, dtype=np.float64)
    threshold = select_validation_threshold(val_scores_arr, percentile=95.0)

    all_labels = []
    all_scores = []
    all_topk_scores = []
    all_masks = []
    all_maps = []
    all_paths = []
    total_time = 0.0
    num_images = 0

    with torch.no_grad():
        for images, labels, masks, paths in test_loader:
            images = images.to(device)

            if device.type == "cuda":
                torch.cuda.synchronize()
            start_t = time.perf_counter()
            scores, a_map = infer_batch(
                model, images, model_name, image_size, sigma, score_method, topk
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
            total_time += time.perf_counter() - start_t

            topk_scores = compute_image_score(a_map, method="topk_mean", topk=topk)

            all_labels.extend(labels.numpy().tolist())
            all_scores.extend(scores.tolist())
            all_topk_scores.extend(topk_scores.tolist())
            all_masks.append(masks.squeeze(1).numpy())
            all_maps.append(a_map)
            all_paths.extend(list(paths))
            num_images += len(images)

    all_labels_arr = np.array(all_labels)
    all_scores_arr = np.array(all_scores)
    all_topk_arr = np.array(all_topk_scores)
    all_masks_arr = np.concatenate(all_masks, axis=0)
    all_maps_arr = np.concatenate(all_maps, axis=0)

    image_auroc = compute_image_auroc(all_labels_arr, all_scores_arr)
    image_auroc_topk = compute_image_auroc(all_labels_arr, all_topk_arr)
    pixel_auroc = compute_pixel_auroc(all_masks_arr, all_maps_arr)

    try:
        pro = compute_pro_score(
            all_masks_arr,
            all_maps_arr,
            integration_limit=config.get("evaluation", {}).get("pro_integration_limit", 0.3),
        )
    except Exception:
        pro = 0.0

    thresh_metrics = compute_threshold_metrics(all_labels_arr, all_scores_arr, threshold)
    oracle_thresh, oracle_f1 = compute_oracle_threshold(all_labels_arr, all_scores_arr)
    oracle_metrics = compute_threshold_metrics(all_labels_arr, all_scores_arr, oracle_thresh)

    ms_per_image = (total_time / max(num_images, 1)) * 1000.0
    num_params = sum(p.numel() for p in model.parameters())
    if hasattr(model, "get_model_size_mb"):
        model_size_mb = float(model.get_model_size_mb())
    else:
        param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
        buf_bytes = sum(b.numel() * b.element_size() for b in model.buffers())
        model_size_mb = (param_bytes + buf_bytes) / (1024 ** 2)

    results: Dict[str, Any] = {
        "image_auroc": image_auroc,
        "image_auroc_topk": image_auroc_topk,
        "pixel_auroc": pixel_auroc,
        "pro_score": pro,
        "threshold": threshold,
        "accuracy": thresh_metrics["accuracy"],
        "precision": thresh_metrics["precision"],
        "recall": thresh_metrics["recall"],
        "f1": thresh_metrics["f1"],
        "confusion_matrix": thresh_metrics["confusion_matrix"],
        "oracle_threshold": oracle_thresh,
        "oracle_f1": oracle_f1,
        "oracle_accuracy": oracle_metrics["accuracy"],
        "ms_per_image": ms_per_image,
        "num_params": num_params,
        "model_size_mb": model_size_mb,
    }

    if not return_details:
        return results, threshold

    details = {
        "labels": all_labels_arr,
        "scores": all_scores_arr,
        "masks": all_masks_arr,
        "maps": all_maps_arr,
        "paths": all_paths,
        "val_scores": val_scores_arr,
    }
    return results, threshold, details
