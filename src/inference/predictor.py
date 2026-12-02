"""Model loader and Predictor reused by evaluation and the Gradio demo."""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from src.data.transforms import get_transforms
from src.inference.anomaly_map import infer_batch
from src.models.autoencoder import ConvAutoencoder
from src.models.patchcore import PatchCore
from src.models.rd4ad import RD4AD


def load_trained_model(
    model_name: str,
    checkpoint_path: str,
    config: Dict[str, Any],
    device: torch.device,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Instantiate model from config and load saved checkpoint or memory bank."""
    image_size = config["data"]["image_size"]

    if model_name == "ae":
        ae_cfg = config["autoencoder"]
        model: nn.Module = ConvAutoencoder(
            encoder_channels=ae_cfg["encoder_channels"],
            latent_channels=ae_cfg["latent_channels"],
            image_size=image_size,
        )
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
    elif model_name == "rd4ad":
        rd_cfg = config["rd4ad"]
        model = RD4AD(
            teacher_backbone=rd_cfg["teacher_backbone"],
            teacher_layers=rd_cfg["teacher_layers"],
            bottleneck_channels=rd_cfg["bottleneck_channels"],
            image_size=image_size,
        )
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
    elif model_name == "patchcore":
        pc_cfg = config["patchcore"]
        model = PatchCore(
            backbone_name=pc_cfg["backbone"],
            layers=pc_cfg["layers"],
            coreset_sampling_ratio=pc_cfg["coreset_sampling_ratio"],
            num_neighbors=pc_cfg["num_neighbors"],
            device=device,
            image_size=image_size,
            gaussian_sigma=pc_cfg["gaussian_sigma"],
        )
        checkpoint = model.load(checkpoint_path)
    else:
        raise ValueError(f"Unknown model: {model_name}")

    model.to(device)
    model.eval()
    return model, checkpoint


class Predictor:
    """Single-image and batch inference wrapper sharing evaluation scoring logic."""

    def __init__(
        self,
        model_name: str,
        checkpoint_path: str,
        config: Dict[str, Any],
        device: torch.device = torch.device("cpu"),
        threshold: float = 0.5,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.threshold = threshold
        self.config = config
        self.image_size = config["data"]["image_size"]

        cfg_key = "autoencoder" if model_name == "ae" else model_name
        m_cfg = config.get(cfg_key, {})
        self.sigma = m_cfg.get("gaussian_sigma", 4.0)
        self.score_method = m_cfg.get("score_method", "max")
        self.topk = m_cfg.get("topk", 100)

        self.model, checkpoint = load_trained_model(
            model_name, checkpoint_path, config, device
        )
        if "threshold" in checkpoint:
            self.threshold = float(checkpoint["threshold"])

        self.transform = get_transforms(
            image_size=self.image_size,
            mean=config["data"]["normalize_mean"],
            std=config["data"]["normalize_std"],
            is_train=False,
        )

    @torch.no_grad()
    def predict(self, image: Image.Image) -> Tuple[float, str, np.ndarray]:
        """Return (anomaly_score, verdict, anomaly_map) for a single PIL image."""
        img_tensor = self.transform(image.convert("RGB")).unsqueeze(0)
        scores, anomaly_maps = self.predict_batch(img_tensor)
        score = float(scores[0])
        verdict = "Defective" if score > self.threshold else "Normal"
        return score, verdict, anomaly_maps[0]

    @torch.no_grad()
    def predict_batch(self, images: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
        """Return (scores [B], anomaly_maps [B, H, W]) for an image batch."""
        return infer_batch(
            self.model,
            images.to(self.device),
            self.model_name,
            self.image_size,
            self.sigma,
            self.score_method,
            self.topk,
        )
