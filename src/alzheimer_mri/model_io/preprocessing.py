"""One preprocessing definition derived from model input spec and train statistics."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from alzheimer_mri.common.errors import ModelError


@dataclass(frozen=True)
class PreprocessPlan:
    format_version: int
    source_channels: int
    source_height: int
    source_width: int
    model_channels: int
    model_height: int
    model_width: int
    mean: tuple[float, ...]
    std: tuple[float, ...]
    normalization: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "format_version": self.format_version,
            "source": {
                "channels": self.source_channels,
                "height": self.source_height,
                "width": self.source_width,
            },
            "model": {
                "channels": self.model_channels,
                "height": self.model_height,
                "width": self.model_width,
            },
            "normalization": self.normalization,
            "mean": list(self.mean),
            "std": list(self.std),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PreprocessPlan:
        if int(data.get("format_version", 0)) != 1:
            raise ModelError("不支持的预处理方案格式版本")
        try:
            source = data["source"]
            model = data["model"]
            plan = cls(
                format_version=1,
                source_channels=int(source["channels"]),
                source_height=int(source["height"]),
                source_width=int(source["width"]),
                model_channels=int(model["channels"]),
                model_height=int(model["height"]),
                model_width=int(model["width"]),
                mean=tuple(float(value) for value in data["mean"]),
                std=tuple(float(value) for value in data["std"]),
                normalization=str(data["normalization"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ModelError(f"预处理方案字段不完整：{exc}") from exc
        plan.validate()
        return plan

    def validate(self) -> None:
        if self.normalization != "dataset_zscore":
            raise ModelError(f"不支持的归一化方式：{self.normalization!r}")
        if self.source_channels not in {1, 3} or self.model_channels not in {1, 3}:
            raise ModelError("当前仅支持 1 或 3 通道")
        if self.source_channels == 3 and self.model_channels == 1:
            raise ModelError("不支持 3 通道输入转为 1 通道模型")
        if len(self.mean) != self.model_channels or len(self.std) != self.model_channels:
            raise ModelError("归一化均值/标准差数量必须等于模型输入通道数")
        if any(value <= 0 for value in self.std):
            raise ModelError("归一化标准差必须为正数")
        if (
            min(
                self.source_height,
                self.source_width,
                self.model_height,
                self.model_width,
            )
            <= 0
        ):
            raise ModelError("预处理尺寸必须为正数")


def build_preprocess_plan(
    *,
    model_channels: int,
    source_channels: int,
    source_height: int,
    source_width: int,
    model_height: int,
    model_width: int,
    mean: Sequence[float],
    std: Sequence[float],
    normalization: str = "dataset_zscore",
) -> PreprocessPlan:
    source_mean = list(mean)
    source_std = list(std)
    if len(source_mean) != source_channels or len(source_std) != source_channels:
        raise ModelError("训练集统计量的通道数与数据通道数不一致")
    if source_channels == model_channels:
        model_mean = source_mean
        model_std = source_std
    elif source_channels == 1 and model_channels == 3:
        model_mean = source_mean * 3
        model_std = source_std * 3
    else:
        raise ModelError(f"不支持从 {source_channels} 通道转换到 {model_channels} 通道")
    plan = PreprocessPlan(
        format_version=1,
        source_channels=source_channels,
        source_height=source_height,
        source_width=source_width,
        model_channels=model_channels,
        model_height=model_height,
        model_width=model_width,
        mean=tuple(float(value) for value in model_mean),
        std=tuple(float(value) for value in model_std),
        normalization=normalization,
    )
    plan.validate()
    return plan
