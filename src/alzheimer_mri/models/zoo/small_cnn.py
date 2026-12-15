"""A small from-scratch CNN baseline."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from alzheimer_mri.common.errors import ModelError
from alzheimer_mri.models.registry import register_model


class SmallCNN(nn.Module):
    def __init__(
        self,
        num_classes: int,
        in_channels: int,
        conv_channels: Sequence[int] = (16, 32, 64),
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if not conv_channels:
            raise ModelError("small_cnn 的 conv_channels 不能为空")
        layers: list[nn.Module] = []
        current = in_channels
        for width in conv_channels:
            width = int(width)
            if width <= 0:
                raise ModelError("small_cnn 的卷积通道数必须为正整数")
            layers.extend(
                [
                    nn.Conv2d(current, width, kernel_size=3, padding=1),
                    nn.BatchNorm2d(width),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(kernel_size=2),
                ]
            )
            current = width
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=float(dropout)),
            nn.Linear(current, num_classes),
        )

    def forward(self, batch: torch.Tensor) -> torch.Tensor:
        features = self.pool(self.features(batch))
        return self.classifier(features)


@register_model("small_cnn")
def build(
    *,
    num_classes: int,
    in_channels: int,
    weights: str | None = None,
    conv_channels: Sequence[int] = (16, 32, 64),
    dropout: float = 0.2,
) -> nn.Module:
    if weights is not None:
        raise ModelError("small_cnn 不支持预训练权重")
    return SmallCNN(
        num_classes=num_classes,
        in_channels=in_channels,
        conv_channels=conv_channels,
        dropout=dropout,
    )
