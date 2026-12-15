"""ImageNet-pretrained MobileNetV3-Small transfer model."""

from __future__ import annotations

from torch import nn
from torchvision import models

from alzheimer_mri.common.errors import ModelError
from alzheimer_mri.models.registry import register_model


@register_model("mobilenet_v3_small")
def build(
    *,
    num_classes: int,
    in_channels: int,
    weights: str | None = None,
) -> nn.Module:
    if in_channels != 3:
        raise ModelError("mobilenet_v3_small 只接受 3 通道输入")
    try:
        model = models.mobilenet_v3_small(weights=weights)
    except Exception as exc:
        raise ModelError(f"无法构建 mobilenet_v3_small（weights={weights!r}）：{exc}") from exc
    last = model.classifier[-1]
    if not isinstance(last, nn.Linear):
        raise ModelError("mobilenet_v3_small 的末层结构不符合预期")
    model.classifier[-1] = nn.Linear(last.in_features, num_classes)
    return model
