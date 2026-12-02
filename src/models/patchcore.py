"""PatchCore wrapper - no training, benchmark only (non-trained reference).

Uses pretrained Wide-ResNet50 mid-level features (layer2 + layer3),
local 3x3 patch aggregation, coreset-subsampled memory bank, and
nearest-neighbour distance as the anomaly score.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter
from sklearn.random_projection import SparseRandomProjection, johnson_lindenstrauss_min_dim
from torch.utils.data import DataLoader
from torchvision.models import Wide_ResNet50_2_Weights, wide_resnet50_2
from tqdm import tqdm

from src.inference.anomaly_map import compute_image_score


class PatchCore(nn.Module):
    """PatchCore anomaly detection (memory-bank based, non-trained reference).

    Args:
        backbone_name: Backbone for feature extraction.
        layers: Layers to extract features from.
        coreset_sampling_ratio: Fraction of patches to keep in memory bank.
        num_neighbors: Number of nearest neighbors considered for scoring.
        device: Computation device.
        image_size: Input image size.
        gaussian_sigma: Sigma for Gaussian smoothing of anomaly map.
        patch_kernel_size: Kernel size for local patch aggregation.
    """

    def __init__(
        self,
        backbone_name: str = "wide_resnet50_2",
        layers: Optional[List[str]] = None,
        coreset_sampling_ratio: float = 0.1,
        num_neighbors: int = 9,
        device: torch.device = torch.device("cpu"),
        image_size: int = 256,
        gaussian_sigma: float = 4.0,
        patch_kernel_size: int = 3,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        if backbone_name != "wide_resnet50_2":
            raise ValueError(f"Unsupported PatchCore backbone: {backbone_name}")
        self.layers = layers if layers is not None else ["layer2", "layer3"]
        self.coreset_sampling_ratio = coreset_sampling_ratio
        self.num_neighbors = num_neighbors
        self.device = device
        self.image_size = image_size
        self.gaussian_sigma = gaussian_sigma
        self.patch_kernel_size = patch_kernel_size

        # Load frozen pretrained backbone
        self.backbone = wide_resnet50_2(weights=Wide_ResNet50_2_Weights.DEFAULT)
        self.backbone.eval()
        self.backbone.to(device)
        for param in self.backbone.parameters():
            param.requires_grad = False

        # Memory bank stored as buffer so .to(device) & state_dict handle it cleanly
        self.register_buffer("memory_bank", None)

        # Feature hooks
        self._features: Dict[str, torch.Tensor] = {}
        self._register_hooks()

    def train(self, mode: bool = True) -> "PatchCore":
        """Keep backbone permanently in eval mode (PatchCore has no training)."""
        super().train(False)
        self.backbone.eval()
        return self

    def _register_hooks(self) -> None:
        """Register forward hooks to capture intermediate features."""

        def hook_fn(name: str):
            def hook(module, input, output):
                self._features[name] = output

            return hook

        for name in self.layers:
            layer = getattr(self.backbone, name)
            layer.register_forward_hook(hook_fn(name))

    @torch.no_grad()
    def _extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract locally aggregated multi-scale patch features.

        Args:
            x: Input tensor [B, 3, H, W].

        Returns:
            Patch features [B, num_patches, feature_dim].
        """
        self._features = {}
        _ = self.backbone(x)

        features: List[torch.Tensor] = []
        target_size = None
        pad = self.patch_kernel_size // 2

        for name in self.layers:
            feat = self._features[name]  # [B, C, h, w]
            # Local neighborhood patch aggregation (PatchCore paper)
            feat = F.avg_pool2d(
                feat,
                kernel_size=self.patch_kernel_size,
                stride=1,
                padding=pad,
            )
            if target_size is None:
                target_size = feat.shape[2:]
            if feat.shape[2:] != target_size:
                feat = F.interpolate(
                    feat, size=target_size, mode="bilinear", align_corners=False
                )
            features.append(feat)

        combined = torch.cat(features, dim=1)  # [B, C_total, h, w]
        B, C, h, w = combined.shape
        patches = combined.permute(0, 2, 3, 1).reshape(B, h * w, C)
        return patches

    def fit(self, dataloader: DataLoader) -> None:
        """Build coreset-subsampled memory bank from normal training images.

        Args:
            dataloader: DataLoader yielding normal training images.
        """
        self.backbone.eval()
        self.backbone.to(self.device)
        all_patches: List[torch.Tensor] = []

        for batch in tqdm(dataloader, desc="PatchCore (Reference): Extracting features"):
            images = batch[0].to(self.device)
            patches = self._extract_features(images)  # [B, N, C]
            # Store in float16 on CPU to halve system RAM footprint on large categories
            all_patches.append(patches.half().cpu())

        flat_patches = torch.cat(all_patches, dim=0).reshape(-1, all_patches[0].shape[-1])
        del all_patches
        num_patches = flat_patches.shape[0]
        num_selected = max(1, int(num_patches * self.coreset_sampling_ratio))

        if num_selected < num_patches:
            try:
                target_dim = min(
                    flat_patches.shape[1],
                    int(johnson_lindenstrauss_min_dim(n_samples=num_patches, eps=0.9)),
                )
                projector = SparseRandomProjection(n_components=target_dim, random_state=42)
                projector.fit(flat_patches[:1].float().numpy())
                # Transform in chunks to avoid duplicating full float32 matrix in RAM
                proj_chunks = []
                for start in range(0, num_patches, 32768):
                    end = min(start + 32768, num_patches)
                    chunk_np = flat_patches[start:end].float().numpy()
                    proj_chunks.append(torch.from_numpy(projector.transform(chunk_np)).float())
                proj_tensor = torch.cat(proj_chunks, dim=0)
                del proj_chunks
            except Exception:
                proj_tensor = flat_patches.float()

            indices = self._farthest_point_sampling(proj_tensor, num_selected)
            del proj_tensor
            selected = flat_patches[indices].float()
        else:
            selected = flat_patches.float()
        del flat_patches

        self.memory_bank = selected.to(self.device)
        print(
            f"PatchCore memory bank: {self.memory_bank.shape[0]} patches "
            f"(from {num_patches}, ratio={self.coreset_sampling_ratio})"
        )

    def _farthest_point_sampling(
        self, features: torch.Tensor, num_samples: int
    ) -> List[int]:
        """Fast greedy farthest point sampling using precomputed squared norms.

        Runs on self.device when possible to avoid slow CPU loops.

        Args:
            features: Feature matrix [N, D].
            num_samples: Number of patches to select.

        Returns:
            List of selected patch indices.
        """
        N = features.shape[0]
        if num_samples >= N:
            return list(range(N))

        work_dev = self.device
        feats = features.to(work_dev, dtype=torch.float32)
        feat_norm_sq = (feats ** 2).sum(dim=1)  # [N]

        selected: List[int] = [0]
        min_distances = torch.full((N,), float("inf"), device=work_dev)

        for _ in tqdm(range(num_samples - 1), desc="PatchCore coreset sampling", leave=False):
            last_idx = selected[-1]
            # ||x - c||^2 = ||x||^2 + ||c||^2 - 2 x.c (no [N, D] temp allocation)
            dots = torch.mv(feats, feats[last_idx])
            dists_sq = feat_norm_sq + feat_norm_sq[last_idx] - 2.0 * dots
            min_distances = torch.minimum(min_distances, dists_sq)
            next_idx = int(torch.argmax(min_distances).item())
            selected.append(next_idx)

        return selected

    @torch.no_grad()
    def predict(
        self,
        x: torch.Tensor,
        score_method: str = "max",
        topk: int = 100,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute nearest-neighbour anomaly scores and maps for input images.

        Args:
            x: Input tensor [B, 3, H, W].
            score_method: Image score aggregation ('max' or 'topk_mean').
            topk: Top-k pixels for 'topk_mean'.

        Returns:
            Tuple of (scores [B], anomaly_maps [B, H, W]).
        """
        assert self.memory_bank is not None, "Must call fit() or load() first"

        x = x.to(self.device)
        memory = self.memory_bank.to(self.device)
        patches = self._extract_features(x)  # [B, N, C]
        B, N, _ = patches.shape
        M = memory.shape[0]
        k = min(max(1, self.num_neighbors), M)

        maps_list: List[np.ndarray] = []
        raw_scores: List[float] = []
        chunk_size = 512  # keeps peak VRAM small on 4 GB GPUs

        for i in range(B):
            min_dists_chunks = []
            topk_chunks = []
            for start in range(0, N, chunk_size):
                end = min(start + chunk_size, N)
                dists = torch.cdist(patches[i, start:end], memory)  # [chunk, M]
                if k > 1:
                    tk_d, _ = torch.topk(dists, k=k, dim=1, largest=False)
                    min_dists_chunks.append(tk_d[:, 0])
                    topk_chunks.append(tk_d)
                else:
                    min_d, _ = dists.min(dim=1)
                    min_dists_chunks.append(min_d)

            min_dists = torch.cat(min_dists_chunks, dim=0)  # [N]

            # PatchCore density-reweighted image score when k > 1
            if k > 1:
                all_tk = torch.cat(topk_chunks, dim=0)  # [N, k]
                max_patch_idx = int(torch.argmax(min_dists).item())
                nn_dists = all_tk[max_patch_idx]
                weights = torch.softmax(nn_dists, dim=0)
                w = 1.0 - float(weights[0].item())
                raw_scores.append(w * float(nn_dists[0].item()))
            else:
                raw_scores.append(float(min_dists.max().item()))

            h = w_spatial = int(N ** 0.5)
            anomaly_map = min_dists.reshape(h, w_spatial).unsqueeze(0).unsqueeze(0).float()
            anomaly_map = F.interpolate(
                anomaly_map,
                size=(self.image_size, self.image_size),
                mode="bilinear",
                align_corners=False,
            ).squeeze().cpu().numpy()

            anomaly_map = gaussian_filter(anomaly_map, sigma=self.gaussian_sigma)
            maps_list.append(anomaly_map)

        anomaly_maps = np.stack(maps_list)
        if score_method == "topk_mean":
            scores = compute_image_score(anomaly_maps, method="topk_mean", topk=topk)
        else:
            scores = np.array(raw_scores, dtype=np.float64)

        return scores, anomaly_maps

    def get_model_size_mb(self) -> float:
        """Compute total memory footprint (backbone + memory bank) in MB."""
        param_bytes = sum(p.numel() * p.element_size() for p in self.parameters())
        bank_bytes = (
            self.memory_bank.numel() * self.memory_bank.element_size()
            if self.memory_bank is not None
            else 0
        )
        return (param_bytes + bank_bytes) / (1024 ** 2)

    def save(self, path: str, threshold: Optional[float] = None) -> None:
        """Save memory bank and metadata to disk.

        Args:
            path: Destination file path.
            threshold: Optional validation-chosen decision threshold.
        """
        state: Dict[str, Any] = {
            "memory_bank": self.memory_bank.cpu() if self.memory_bank is not None else None,
            "config": {
                "backbone_name": self.backbone_name,
                "layers": self.layers,
                "coreset_sampling_ratio": self.coreset_sampling_ratio,
                "num_neighbors": self.num_neighbors,
                "image_size": self.image_size,
                "gaussian_sigma": self.gaussian_sigma,
                "patch_kernel_size": self.patch_kernel_size,
            },
        }
        if threshold is not None:
            state["threshold"] = float(threshold)
        torch.save(state, path)

    def load(self, path: str) -> Dict[str, Any]:
        """Load memory bank from disk.

        Args:
            path: Path to saved checkpoint.

        Returns:
            Loaded state dictionary.
        """
        state = torch.load(path, map_location=self.device, weights_only=False)
        if state.get("memory_bank") is not None:
            self.memory_bank = state["memory_bank"].to(self.device)
        return state
