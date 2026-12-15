"""Resolve and construct models from manifest or model-package records."""

from __future__ import annotations

import importlib
import inspect
from collections.abc import Mapping
from typing import Any

import torch

from alzheimer_mri.common.errors import ModelError
from alzheimer_mri.models.manifest import ModelEntry, ModelManifest, require_enabled_model
from alzheimer_mri.models.registry import MODEL_BUILDERS


def validate_model_entry(entry: ModelEntry) -> None:
    """Import the model family and reject unknown or missing constructor params."""

    try:
        importlib.import_module(entry.module)
    except Exception as exc:
        raise ModelError(f"无法导入模型模块 {entry.module!r}：{exc}") from exc
    if entry.name not in MODEL_BUILDERS:
        raise ModelError(
            f"模型模块 {entry.module!r} 没有注册 {entry.name!r}；"
            f"已注册：{', '.join(MODEL_BUILDERS.names())}"
        )
    builder = MODEL_BUILDERS.get(entry.name)
    signature = inspect.signature(builder)
    allowed = set(signature.parameters)
    unknown = sorted(set(entry.params) - allowed)
    if unknown:
        raise ModelError(f"未知模型参数：{', '.join(unknown)}")
    ignored = {"num_classes", "in_channels", "weights"}
    missing = [
        name
        for name, parameter in signature.parameters.items()
        if name not in ignored
        and name not in entry.params
        and parameter.default is inspect.Parameter.empty
    ]
    if missing:
        raise ModelError(f"缺少模型参数：{', '.join(missing)}")


def build_model(
    entry: ModelEntry,
    *,
    num_classes: int,
    weights: str | None,
) -> torch.nn.Module:
    try:
        validate_model_entry(entry)
    except ModelError:
        raise
    builder = MODEL_BUILDERS.get(entry.name)
    try:
        model = builder(
            num_classes=num_classes,
            in_channels=entry.input_channels,
            weights=weights,
            **entry.params,
        )
    except TypeError as exc:
        raise ModelError(f"模型 {entry.name!r} 构造失败：{exc}") from exc
    if not isinstance(model, torch.nn.Module):
        raise ModelError(f"模型 {entry.name!r} 的构造器没有返回 torch.nn.Module")
    return model


def build_from_manifest(
    manifest: ModelManifest,
    name: str,
    *,
    num_classes: int,
) -> tuple[torch.nn.Module, ModelEntry]:
    entry = require_enabled_model(manifest, name)
    model = build_model(entry, num_classes=num_classes, weights=entry.weights)
    return model, entry


def build_from_record(
    record: Mapping[str, Any],
    *,
    num_classes: int,
) -> torch.nn.Module:
    """Build an architecture from a self-contained model-package record.

    Inference and evaluation pass weights=None here: the saved state_dict is
    loaded afterwards and no pretraining download is needed.
    """

    try:
        name = str(record["name"])
        module = str(record["module"])
        params = dict(record.get("params") or {})
        input_channels = int(record["input_channels"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ModelError(f"模型包中的模型记录不完整：{exc}") from exc
    try:
        importlib.import_module(module)
    except Exception as exc:
        raise ModelError(f"无法导入模型模块 {module!r}：{exc}") from exc
    if name not in MODEL_BUILDERS:
        raise ModelError(f"模型 {name!r} 未注册，无法重建模型包中的结构")
    builder = MODEL_BUILDERS.get(name)
    try:
        model = builder(
            num_classes=num_classes,
            in_channels=input_channels,
            weights=None,
            **params,
        )
    except TypeError as exc:
        raise ModelError(f"模型 {name!r} 构造失败：{exc}") from exc
    if not isinstance(model, torch.nn.Module):
        raise ModelError(f"模型 {name!r} 的构造器没有返回 torch.nn.Module")
    return model
