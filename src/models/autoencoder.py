"""Convolutional Autoencoder for unsupervised anomaly detection."""

from __future__ import annotations

from typing import List

import torch
import torch.nn as nn


class ConvAutoencoder(nn.Module):
    """5-block convolutional encoder/decoder with configurable 1x1 latent bottleneck."""

    def __init__(
        self,
        in_channels: int = 3,
        encoder_channels: List[int] = [32, 64, 128, 256, 256],
        latent_channels: int = 128,
        image_size: int = 256,
    ) -> None:
        super().__init__()
        self.image_size = image_size

        encoder_layers = []
        prev_ch = in_channels
        for ch in encoder_channels:
            encoder_layers.extend([
                nn.Conv2d(prev_ch, ch, kernel_size=4, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(ch),
                nn.LeakyReLU(0.2, inplace=True),
            ])
            prev_ch = ch
        self.encoder = nn.Sequential(*encoder_layers)

        self.bottleneck_encode = nn.Sequential(
            nn.Conv2d(encoder_channels[-1], latent_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(latent_channels),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.bottleneck_decode = nn.Sequential(
            nn.Conv2d(latent_channels, encoder_channels[-1], kernel_size=1, bias=False),
            nn.BatchNorm2d(encoder_channels[-1]),
            nn.ReLU(inplace=True),
        )

        decoder_channels = list(reversed(encoder_channels))
        decoder_layers = []
        prev_ch = decoder_channels[0]
        for ch in decoder_channels[1:]:
            decoder_layers.extend([
                nn.ConvTranspose2d(prev_ch, ch, kernel_size=4, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(ch),
                nn.ReLU(inplace=True),
            ])
            prev_ch = ch

        # Linear output because inputs are zero-mean/unit-std ImageNet normalized
        decoder_layers.append(
            nn.ConvTranspose2d(prev_ch, in_channels, kernel_size=4, stride=2, padding=1, bias=False)
        )
        self.decoder = nn.Sequential(*decoder_layers)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode input images [B, C, H, W] into latent feature maps."""
        return self.bottleneck_encode(self.encoder(x))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Reconstruct input images from latent representation."""
        return self.decoder(self.bottleneck_decode(z))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode and reconstruct input batch [B, 3, H, W]."""
        return self.decode(self.encode(x))
