"""Reverse Distillation for Anomaly Detection (RD4AD)."""

from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import Wide_ResNet50_2_Weights, wide_resnet50_2


class MultiScaleFeatureExtractor(nn.Module):
    """Frozen ImageNet-pretrained Wide-ResNet50 multi-scale feature extractor."""

    def __init__(
        self,
        backbone_name: str = "wide_resnet50_2",
        layers: List[str] = ["layer1", "layer2", "layer3"],
    ) -> None:
        super().__init__()
        if backbone_name != "wide_resnet50_2":
            raise ValueError(f"Unsupported teacher backbone: {backbone_name}")
        self.layers = layers

        backbone = wide_resnet50_2(weights=Wide_ResNet50_2_Weights.DEFAULT)
        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3

        for param in self.parameters():
            param.requires_grad = False

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Extract frozen multi-scale features in [layer1, layer2, layer3] order."""
        features = []
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))

        for name in ("layer1", "layer2", "layer3"):
            x = getattr(self, name)(x)
            if name in self.layers:
                features.append(x)

        return features


class ResNetBlock(nn.Module):
    """Residual 3x3 conv block used in bottleneck and student decoder."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.shortcut = nn.Sequential()
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply residual transformation."""
        return self.relu(self.block(x) + self.shortcut(x))


class OneClassBottleneck(nn.Module):
    """Fuse multi-scale teacher feature maps into a single-scale compact embedding."""

    def __init__(
        self,
        teacher_channels: List[int] = [256, 512, 1024],
        bottleneck_channels: int = 256,
    ) -> None:
        super().__init__()
        self.projectors = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(ch, bottleneck_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(bottleneck_channels),
                nn.ReLU(inplace=True),
            )
            for ch in teacher_channels
        )
        self.fusion = ResNetBlock(bottleneck_channels, bottleneck_channels)

    def forward(self, features: List[torch.Tensor]) -> torch.Tensor:
        """Downsample/align teacher scales to deepest resolution and fuse."""
        target_size = features[-1].shape[2:]
        projected = []
        for feat, proj in zip(features, self.projectors):
            p = proj(feat)
            if p.shape[2:] != target_size:
                p = F.interpolate(p, size=target_size, mode="bilinear", align_corners=False)
            projected.append(p)
        return self.fusion(sum(projected))


class StudentDecoder(nn.Module):
    """Reversed ResNet decoder reconstructing multi-scale teacher features."""

    def __init__(
        self,
        bottleneck_channels: int = 256,
        teacher_channels: List[int] = [256, 512, 1024],
    ) -> None:
        super().__init__()
        self.teacher_channels = teacher_channels
        self.decoders = nn.ModuleList([
            ResNetBlock(bottleneck_channels, teacher_channels[2]),
            nn.Sequential(
                nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                ResNetBlock(teacher_channels[2], teacher_channels[1]),
            ),
            nn.Sequential(
                nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                ResNetBlock(teacher_channels[1], teacher_channels[0]),
            ),
        ])

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Decode bottleneck embedding back to [layer1, layer2, layer3] scales."""
        d3 = self.decoders[0](x)
        d2 = self.decoders[1](d3)
        d1 = self.decoders[2](d2)
        return [d1, d2, d3]


class RD4AD(nn.Module):
    """Reverse Distillation: frozen WRN50 teacher, trainable bottleneck & student."""

    def __init__(
        self,
        teacher_backbone: str = "wide_resnet50_2",
        teacher_layers: List[str] = ["layer1", "layer2", "layer3"],
        bottleneck_channels: int = 256,
        image_size: int = 256,
    ) -> None:
        super().__init__()
        self.image_size = image_size
        self.teacher = MultiScaleFeatureExtractor(teacher_backbone, teacher_layers)
        self.teacher.eval()
        self.teacher_channels = [256, 512, 1024]

        self.bottleneck = OneClassBottleneck(
            teacher_channels=self.teacher_channels,
            bottleneck_channels=bottleneck_channels,
        )
        self.student = StudentDecoder(
            bottleneck_channels=bottleneck_channels,
            teacher_channels=self.teacher_channels,
        )

    def forward(self, x: torch.Tensor) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """Extract frozen teacher features and predict student reconstructions."""
        with torch.no_grad():
            teacher_features = self.teacher(x)
        student_features = self.student(self.bottleneck(teacher_features))
        return teacher_features, student_features

    def train(self, mode: bool = True) -> "RD4AD":
        """Keep frozen teacher permanently in eval mode so BatchNorm uses ImageNet stats."""
        super().train(mode)
        self.teacher.eval()
        return self

    def get_trainable_parameters(self) -> list:
        """Return parameters for bottleneck and student decoder only."""
        return list(self.bottleneck.parameters()) + list(self.student.parameters())
