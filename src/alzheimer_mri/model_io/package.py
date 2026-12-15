"""Model package format v1: the only contract between training and consumers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from alzheimer_mri.common.errors import ModelPackageError
from alzheimer_mri.common.paths import utc_now_iso
from alzheimer_mri.model_io.preprocessing import PreprocessPlan
from alzheimer_mri.models.loading import build_from_record

FORMAT_VERSION = 1
PACKAGE_FILENAME = "model.pt"


@dataclass(frozen=True)
class ModelPackage:
    path: Path
    model: torch.nn.Module
    plan: PreprocessPlan
    classes: tuple[dict[str, Any], ...]
    snapshot_fingerprint: str
    dataset: str
    model_record: dict[str, Any]
    payload: dict[str, Any]
    device: str = "cpu"

    @property
    def model_name(self) -> str:
        return str(self.model_record["name"])


def package_file(path: str | Path) -> Path:
    target = Path(path)
    if target.is_dir():
        target = target / PACKAGE_FILENAME
    if not target.is_file():
        raise ModelPackageError(f"模型包不存在：{target}")
    return target


def save_model_package(
    path: str | Path,
    *,
    model_record: Mapping[str, Any],
    state_dict: Mapping[str, Any],
    plan: PreprocessPlan,
    classes: Sequence[Mapping[str, Any]],
    snapshot_fingerprint: str,
    dataset: str,
    config_fingerprint: str,
    code_version: Mapping[str, Any],
    train_config: Mapping[str, Any],
    training_summary: Mapping[str, Any],
) -> Path:
    target = Path(path)
    if target.is_dir() or target.suffix != ".pt":
        target = target / PACKAGE_FILENAME
    target.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "format_version": FORMAT_VERSION,
        "model": dict(model_record),
        "state_dict": {key: value.detach().cpu() for key, value in state_dict.items()},
        "preprocessing": plan.to_dict(),
        "classes": [dict(item) for item in classes],
        "snapshot_fingerprint": snapshot_fingerprint,
        "dataset": dataset,
        "config_fingerprint": config_fingerprint,
        "code_version": dict(code_version),
        "train_config": dict(train_config),
        "training_summary": dict(training_summary),
        "created_at": utc_now_iso(),
    }
    torch.save(payload, target)
    return target


def load_model_package(
    path: str | Path,
    *,
    device: str = "cpu",
    expected_snapshot: str | None = None,
) -> ModelPackage:
    target = package_file(path)
    try:
        payload = torch.load(target, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ModelPackageError(f"模型包无法读取：{target}：{exc}") from exc
    if not isinstance(payload, dict):
        raise ModelPackageError("模型包顶层必须是字典")
    if int(payload.get("format_version", 0)) != FORMAT_VERSION:
        raise ModelPackageError(f"不支持的模型包格式版本：{payload.get('format_version')}")
    required = {
        "model",
        "state_dict",
        "preprocessing",
        "classes",
        "snapshot_fingerprint",
        "dataset",
    }
    missing = [key for key in required if key not in payload]
    if missing:
        raise ModelPackageError(f"模型包缺少字段：{', '.join(sorted(missing))}")
    if expected_snapshot is not None and payload["snapshot_fingerprint"] != expected_snapshot:
        raise ModelPackageError(
            f"模型包数据快照不匹配：期望 {expected_snapshot}，"
            f"实际 {payload['snapshot_fingerprint']}"
        )
    try:
        plan = PreprocessPlan.from_dict(payload["preprocessing"])
        classes = tuple(dict(item) for item in payload["classes"])
        class_labels = sorted(int(item["label"]) for item in classes)
        if class_labels != list(range(len(classes))):
            raise ModelPackageError("模型包类别表 label 不连续")
        model = build_from_record(payload["model"], num_classes=len(classes))
        model.load_state_dict(payload["state_dict"], strict=True)
        model.to(device)
        model.eval()
    except ModelPackageError:
        raise
    except Exception as exc:
        raise ModelPackageError(f"模型包加载失败：{target}：{exc}") from exc
    return ModelPackage(
        path=target,
        model=model,
        plan=plan,
        classes=classes,
        snapshot_fingerprint=str(payload["snapshot_fingerprint"]),
        dataset=str(payload["dataset"]),
        model_record=dict(payload["model"]),
        payload=payload,
        device=device,
    )


def parameter_count(model: torch.nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())
