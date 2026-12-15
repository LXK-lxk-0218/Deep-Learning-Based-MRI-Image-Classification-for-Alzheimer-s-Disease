"""Read and preprocess images with the same code path for training and inference."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import torch
import torch.nn.functional as functional

from alzheimer_mri.common.errors import InputValidationError
from alzheimer_mri.common.images import ImageDecodeError, read_image
from alzheimer_mri.model_io.preprocessing import PreprocessPlan

Augment = Callable[[torch.Tensor], torch.Tensor]


def read_source_tensor(
    path: Path,
    plan: PreprocessPlan,
    *,
    display_path: str | None = None,
) -> torch.Tensor:
    label = display_path or str(path)
    try:
        decoded = read_image(path)
    except ImageDecodeError as exc:
        raise InputValidationError(f"{label}: 无法解码图像：{exc}") from exc
    if (decoded.height, decoded.width) != (plan.source_height, plan.source_width):
        raise InputValidationError(
            f"{label}: 尺寸不符，期望 {plan.source_width}×{plan.source_height}，"
            f"实际 {decoded.width}×{decoded.height}"
        )
    if decoded.channels != plan.source_channels:
        raise InputValidationError(
            f"{label}: 通道不符，期望 {plan.source_channels} 通道，实际 {decoded.channels} 通道"
        )
    return torch.from_numpy(decoded.array)


def preprocess_tensor(
    image: torch.Tensor,
    plan: PreprocessPlan,
    *,
    augment: Augment | None = None,
) -> torch.Tensor:
    tensor = image.to(dtype=torch.float32)
    if augment is not None:
        tensor = augment(tensor)
    if tuple(tensor.shape[-2:]) != (plan.model_height, plan.model_width):
        tensor = functional.interpolate(
            tensor.unsqueeze(0),
            size=(plan.model_height, plan.model_width),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)
    if tensor.shape[0] != plan.source_channels:
        raise InputValidationError(
            f"预处理后通道数异常：期望 {plan.source_channels}，实际 {tensor.shape[0]}"
        )
    if plan.model_channels == 3 and tensor.shape[0] == 1:
        tensor = tensor.expand(3, -1, -1)
    if tensor.shape[0] != plan.model_channels:
        raise InputValidationError(
            f"模型通道数不符：期望 {plan.model_channels}，实际 {tensor.shape[0]}"
        )
    mean = torch.tensor(plan.mean, dtype=torch.float32).view(-1, 1, 1)
    std = torch.tensor(plan.std, dtype=torch.float32).view(-1, 1, 1)
    return (tensor - mean) / std


def load_and_preprocess(
    path: Path,
    plan: PreprocessPlan,
    *,
    augment: Augment | None = None,
    display_path: str | None = None,
) -> torch.Tensor:
    image = read_source_tensor(path, plan, display_path=display_path)
    return preprocess_tensor(image, plan, augment=augment)
