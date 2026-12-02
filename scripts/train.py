"""Training CLI for ConvAutoencoder, RD4AD, and PatchCore (memory bank)."""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from src.config import load_config, validate_config
from src.data.dataset import create_dataloaders
from src.models.autoencoder import ConvAutoencoder
from src.models.patchcore import PatchCore
from src.models.rd4ad import RD4AD
from src.training.losses import CombinedAELoss, MultiScaleCosineLoss
from src.training.trainer import Trainer
from src.utils.device import get_device
from src.utils.seed import set_seed
from src.visualization.plots import plot_training_curves


def rd4ad_loss_fn(model: RD4AD, images: torch.Tensor, criterion: MultiScaleCosineLoss) -> torch.Tensor:
    """Compute multi-scale cosine distillation loss between frozen teacher and student."""
    teacher_features, student_features = model(images)
    return criterion(teacher_features, student_features)


def train_ae(
    config: Dict[str, Any],
    category: str,
    device: torch.device,
    epochs_override: Optional[int] = None,
) -> Dict[str, list]:
    """Train ConvAutoencoder on normal training images and save training curves."""
    ae_cfg = config["autoencoder"]
    train_loader, val_loader, _ = create_dataloaders(config, category, device, augment_train=True)
    print(f"  Train samples: {len(train_loader.dataset)}, Val samples: {len(val_loader.dataset)}")

    model = ConvAutoencoder(
        encoder_channels=ae_cfg["encoder_channels"],
        latent_channels=ae_cfg["latent_channels"],
        image_size=config["data"]["image_size"],
    )
    criterion = CombinedAELoss(
        use_ssim=ae_cfg.get("use_ssim_loss", False),
        ssim_weight=ae_cfg.get("ssim_weight", 0.5),
    )
    optimizer = torch.optim.Adam(
        model.parameters(), lr=ae_cfg["learning_rate"], weight_decay=ae_cfg["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=ae_cfg["scheduler_patience"], factor=ae_cfg["scheduler_factor"]
    )

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        device=device,
        scheduler=scheduler,
        use_amp=config["hardware"]["use_amp"],
        checkpoint_dir=config["project"]["checkpoint_dir"],
        model_name="ae",
        category=category,
        early_stopping_patience=ae_cfg["early_stopping_patience"],
        log_dir=config["project"]["log_dir"],
    )

    epochs = epochs_override if epochs_override is not None else ae_cfg["epochs"]
    history = trainer.train(train_loader, val_loader, epochs=epochs)

    curve_path = os.path.join(
        config["project"]["results_dir"], "plots", f"ae_{category}_training_curves.png"
    )
    plot_training_curves(history, curve_path, title=f"AE - {category}")
    return history


def train_rd4ad(
    config: Dict[str, Any],
    category: str,
    device: torch.device,
    epochs_override: Optional[int] = None,
) -> Dict[str, list]:
    """Train RD4AD bottleneck and student decoder with frozen WRN50 teacher."""
    rd_cfg = config["rd4ad"]
    train_loader, val_loader, _ = create_dataloaders(config, category, device, augment_train=True)
    print(f"  Train samples: {len(train_loader.dataset)}, Val samples: {len(val_loader.dataset)}")

    model = RD4AD(
        teacher_backbone=rd_cfg["teacher_backbone"],
        teacher_layers=rd_cfg["teacher_layers"],
        bottleneck_channels=rd_cfg["bottleneck_channels"],
        image_size=config["data"]["image_size"],
    )
    criterion = MultiScaleCosineLoss()
    optimizer = torch.optim.Adam(
        model.get_trainable_parameters(),
        lr=rd_cfg["learning_rate"],
        betas=tuple(rd_cfg["betas"]),
        weight_decay=rd_cfg["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=rd_cfg["scheduler_patience"], factor=rd_cfg["scheduler_factor"]
    )

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        device=device,
        scheduler=scheduler,
        use_amp=config["hardware"]["use_amp"],
        checkpoint_dir=config["project"]["checkpoint_dir"],
        model_name="rd4ad",
        category=category,
        early_stopping_patience=rd_cfg["early_stopping_patience"],
        log_dir=config["project"]["log_dir"],
    )

    epochs = epochs_override if epochs_override is not None else rd_cfg["epochs"]
    history = trainer.train(
        train_loader, val_loader, epochs=epochs, compute_loss_fn=rd4ad_loss_fn
    )

    curve_path = os.path.join(
        config["project"]["results_dir"], "plots", f"rd4ad_{category}_training_curves.png"
    )
    plot_training_curves(history, curve_path, title=f"RD4AD - {category}")
    return history


def build_patchcore(config: Dict[str, Any], category: str, device: torch.device) -> None:
    """Build and persist the PatchCore coreset memory bank (non-trained reference)."""
    print("  [Non-Trained Reference] Building PatchCore memory bank (no gradient training)")
    pc_cfg = config["patchcore"]
    train_loader, val_loader, _ = create_dataloaders(config, category, device, augment_train=False)
    print(f"  Train samples: {len(train_loader.dataset)}, Val samples: {len(val_loader.dataset)}")

    model = PatchCore(
        backbone_name=pc_cfg["backbone"],
        layers=pc_cfg["layers"],
        coreset_sampling_ratio=pc_cfg["coreset_sampling_ratio"],
        num_neighbors=pc_cfg["num_neighbors"],
        device=device,
        image_size=config["data"]["image_size"],
        gaussian_sigma=pc_cfg["gaussian_sigma"],
    )
    model.fit(train_loader)

    ckpt_dir = Path(config["project"]["checkpoint_dir"]) / "patchcore" / category
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "best.pt"
    model.save(str(ckpt_path))
    print(f"  Saved PatchCore memory bank to: {ckpt_path}")


def main() -> None:
    """Parse CLI arguments and launch model training or PatchCore fitting."""
    parser = argparse.ArgumentParser(description="Train anomaly detection models")
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=["ae", "rd4ad", "patchcore"],
        help="Model: ae, rd4ad, or patchcore (non-trained reference)",
    )
    parser.add_argument("--category", type=str, required=True, help="MVTec category")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Config path")
    parser.add_argument("--epochs", type=int, default=None, help="Optional epoch override")
    parser.add_argument("--lr", type=float, default=None, help="Optional learning rate override")
    parser.add_argument("--batch-size", type=int, default=None, help="Optional batch size override")
    parser.add_argument("--image-size", type=int, default=None, help="Optional image size override")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.batch_size is not None:
        config["data"]["batch_size"] = args.batch_size
    if args.image_size is not None:
        config["data"]["image_size"] = args.image_size
    if args.lr is not None and args.model in ("ae", "rd4ad"):
        cfg_key = "autoencoder" if args.model == "ae" else "rd4ad"
        config[cfg_key]["learning_rate"] = args.lr

    validate_config(config)
    set_seed(config["seed"])

    device = get_device()
    print(f"Running {args.model} on {args.category} (device: {device})")

    start = time.time()
    if args.model == "ae":
        train_ae(config, args.category, device, epochs_override=args.epochs)
    elif args.model == "rd4ad":
        train_rd4ad(config, args.category, device, epochs_override=args.epochs)
    else:
        build_patchcore(config, args.category, device)

    elapsed = time.time() - start
    print(f"Completed in {elapsed / 60:.2f} minutes ({elapsed:.1f}s)")


if __name__ == "__main__":
    main()
