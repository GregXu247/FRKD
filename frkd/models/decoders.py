from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNReLU(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3):
        padding = kernel_size // 2
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class PPM(nn.Module):
    def __init__(self, in_channels: int, channels: int, pool_scales=(1, 2, 3, 6)):
        super().__init__()
        self.ppm_modules = nn.ModuleList(
            [
                nn.Sequential(
                    nn.AdaptiveAvgPool2d(scale),
                    ConvBNReLU(in_channels, channels, kernel_size=1),
                )
                for scale in pool_scales
            ]
        )
        total_channels = in_channels + len(pool_scales) * channels
        self.bottleneck = ConvBNReLU(total_channels, channels, kernel_size=3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = [x]
        size = x.shape[-2:]
        for ppm in self.ppm_modules:
            pooled = ppm(x)
            feats.append(F.interpolate(pooled, size=size, mode="bilinear", align_corners=False))
        return self.bottleneck(torch.cat(feats, dim=1))


class UPerLikeHead(nn.Module):
    """Standard UPerHead-style decoder for isolated DSEC downstream finetuning."""

    def __init__(
        self,
        in_channels: list[int],
        out_channels: int,
        ppm_channels: int = 512,
        pool_scales=(1, 2, 3, 6),
        dropout_ratio: float = 0.1,
    ):
        super().__init__()
        if len(in_channels) != 4:
            raise ValueError(f"UPerLikeHead expects 4 feature stages, got {len(in_channels)}")
        self.ppm = PPM(in_channels[-1], ppm_channels, pool_scales=pool_scales)
        self.lateral_convs = nn.ModuleList(
            [ConvBNReLU(ch, ppm_channels, kernel_size=1) for ch in in_channels[:-1]]
        )
        self.fpn_convs = nn.ModuleList(
            [ConvBNReLU(ppm_channels, ppm_channels, kernel_size=3) for _ in in_channels[:-1]]
        )
        self.fpn_bottleneck = ConvBNReLU(ppm_channels * 4, ppm_channels, kernel_size=3)
        self.dropout = nn.Dropout2d(dropout_ratio) if dropout_ratio > 0 else nn.Identity()
        self.out_channels = ppm_channels
        self.pred = nn.Conv2d(ppm_channels, out_channels, kernel_size=1)

    def forward_features(self, feats: list[torch.Tensor]) -> torch.Tensor:
        laterals = [conv(feat) for conv, feat in zip(self.lateral_convs, feats[:-1])]
        laterals.append(self.ppm(feats[-1]))
        for idx in range(len(laterals) - 1, 0, -1):
            up = F.interpolate(
                laterals[idx],
                size=laterals[idx - 1].shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            laterals[idx - 1] = laterals[idx - 1] + up
        outs = []
        for idx, lateral in enumerate(laterals[:-1]):
            outs.append(self.fpn_convs[idx](lateral))
        outs.append(laterals[-1])
        target_size = outs[0].shape[-2:]
        outs = [
            F.interpolate(feat, size=target_size, mode="bilinear", align_corners=False)
            if feat.shape[-2:] != target_size
            else feat
            for feat in outs
        ]
        fused = self.fpn_bottleneck(torch.cat(outs, dim=1))
        return fused

    def forward(self, feats: list[torch.Tensor], output_size: tuple[int, int]) -> torch.Tensor:
        fused = self.forward_features(feats)
        logits = self.pred(self.dropout(fused))
        return F.interpolate(logits, size=output_size, mode="bilinear", align_corners=False)


class DepthHead(nn.Module):
    def __init__(
        self,
        in_channels: list[int],
        decoder_channels: int = 512,
        pool_scales=(1, 2, 3, 6),
        dropout_ratio: float = 0.1,
    ):
        super().__init__()
        self.decoder = UPerLikeHead(
            in_channels=in_channels,
            out_channels=decoder_channels,
            ppm_channels=decoder_channels,
            pool_scales=pool_scales,
            dropout_ratio=dropout_ratio,
        )
        self.pred = nn.Sequential(
            nn.Conv2d(decoder_channels, decoder_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(decoder_channels, 1, kernel_size=3, padding=1),
        )

    def forward(self, feats: list[torch.Tensor], output_size: tuple[int, int]) -> torch.Tensor:
        dense_feat = self.decoder.forward_features(feats)
        depth = self.pred(dense_feat)
        return F.interpolate(depth, size=output_size, mode="bilinear", align_corners=False)
