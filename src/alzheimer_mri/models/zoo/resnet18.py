"""ImageNet-pretrained ResNet-18 transfer model."""

from __future__ import annotations

from torch import nn
from torchvision import models

from alzheimer_mri.common.errors import ModelError
from alzheimer_mri.models.registry import register_model


@register_model("resnet18")
def build(
    *,
    num_classes: int,
    in_channels: int,
    weights: str | None = None,
) -> nn.Module:
    if in_channels != 3:
        raise ModelError("resnet18 只接受 3 通道输入")
    try:
        model = models.resnet18(weights=weights)
    except Exception as exc:
        raise ModelError(f"无法构建 resnet18（weights={weights!r}）：{exc}") from exc
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model
