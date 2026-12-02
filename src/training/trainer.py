"""Generic training loop with AMP, scheduler, early stopping, and checkpointing."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.training.early_stopping import EarlyStopping
from src.utils.logger import setup_logger


class Trainer:
    """Shared training loop for reconstruction and distillation models."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module,
        device: torch.device,
        scheduler: Optional[Any] = None,
        use_amp: bool = False,
        checkpoint_dir: str = "checkpoints",
        model_name: str = "model",
        category: str = "category",
        early_stopping_patience: int = 15,
        log_dir: str = "results/logs",
    ) -> None:
        self.model = model.to(device)
        self.optimizer = optimizer
        self.criterion = criterion
        self.device = device
        self.scheduler = scheduler
        self.use_amp = bool(use_amp and device.type == "cuda")
        self.model_name = model_name
        self.category = category

        self.ckpt_dir = Path(checkpoint_dir) / model_name / category
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

        self.early_stopping = EarlyStopping(patience=early_stopping_patience)
        self.scaler = torch.amp.GradScaler("cuda") if self.use_amp else None
        self.logger = setup_logger(
            name=f"{model_name}_{category}",
            log_dir=log_dir,
            log_file=f"{model_name}_{category}.log",
        )
        self.history: Dict[str, list] = {
            "train_loss": [],
            "val_loss": [],
            "lr": [],
            "epoch_time": [],
        }

    def train_one_epoch(
        self,
        train_loader: DataLoader,
        epoch: int,
        compute_loss_fn: Optional[Callable] = None,
    ) -> float:
        """Run one training epoch and return mean batch loss."""
        self.model.train()
        total_loss = 0.0
        num_batches = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}", leave=False)
        for batch in pbar:
            images = batch[0].to(self.device)
            self.optimizer.zero_grad()

            with torch.amp.autocast("cuda", enabled=self.use_amp):
                loss = (
                    compute_loss_fn(self.model, images, self.criterion)
                    if compute_loss_fn
                    else self.criterion(self.model(images), images)
                )

            if self.scaler is not None:
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                self.optimizer.step()

            total_loss += loss.item()
            num_batches += 1
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        return total_loss / max(num_batches, 1)

    @torch.no_grad()
    def validate(
        self,
        val_loader: DataLoader,
        compute_loss_fn: Optional[Callable] = None,
    ) -> float:
        """Compute mean validation loss on held-out normal images."""
        self.model.eval()
        total_loss = 0.0
        num_batches = 0

        for batch in val_loader:
            images = batch[0].to(self.device)
            loss = (
                compute_loss_fn(self.model, images, self.criterion)
                if compute_loss_fn
                else self.criterion(self.model(images), images)
            )
            total_loss += loss.item()
            num_batches += 1

        return total_loss / max(num_batches, 1)

    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int,
        compute_loss_fn: Optional[Callable] = None,
    ) -> Dict[str, list]:
        """Run training with LR scheduling, early stopping, and best checkpointing."""
        self.logger.info(f"Starting training: {self.model_name} on {self.category}")
        self.logger.info(f"Epochs: {epochs}, Device: {self.device}")

        best_val_loss = float("inf")

        for epoch in range(1, epochs + 1):
            start_time = time.time()
            train_loss = self.train_one_epoch(train_loader, epoch, compute_loss_fn)
            val_loss = self.validate(val_loader, compute_loss_fn)
            epoch_time = time.time() - start_time
            current_lr = self.optimizer.param_groups[0]["lr"]

            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["lr"].append(current_lr)
            self.history["epoch_time"].append(epoch_time)

            msg = (
                f"Epoch {epoch}/{epochs} | "
                f"Train Loss: {train_loss:.6f} | "
                f"Val Loss: {val_loss:.6f} | "
                f"LR: {current_lr:.2e} | "
                f"Time: {epoch_time:.1f}s"
            )
            self.logger.info(msg)
            print(msg)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                self.save_checkpoint(epoch, val_loss, is_best=True)

            if self.scheduler is not None:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_loss)
                else:
                    self.scheduler.step()

            if self.early_stopping(val_loss):
                self.logger.info(f"Early stopping at epoch {epoch}")
                print(f"Early stopping at epoch {epoch}")
                break

        self.logger.info(f"Training complete. Best val loss: {best_val_loss:.6f}")
        return self.history

    def save_checkpoint(
        self,
        epoch: int,
        val_loss: float,
        is_best: bool = False,
    ) -> None:
        """Persist model weights, optimizer state, and training history."""
        state = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "val_loss": val_loss,
            "history": self.history,
        }
        if is_best:
            path = self.ckpt_dir / "best.pt"
            torch.save(state, path)
            self.logger.info(f"Saved best checkpoint: {path}")
