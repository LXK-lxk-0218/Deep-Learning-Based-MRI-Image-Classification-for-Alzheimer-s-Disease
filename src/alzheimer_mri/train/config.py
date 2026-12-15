"""Strict training configuration with CLI overrides and augmentation assembly."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from alzheimer_mri.common.errors import ConfigError, ModelError
from alzheimer_mri.common.fingerprint import config_fingerprint
from alzheimer_mri.common.paths import display_path
from alzheimer_mri.common.schema import ConfigView
from alzheimer_mri.common.yaml_io import load_yaml_mapping
from alzheimer_mri.models.loading import validate_model_entry
from alzheimer_mri.models.manifest import (
    ModelEntry,
    ModelManifest,
    load_models_manifest,
    require_enabled_model,
)
from alzheimer_mri.train.augmentations import (
    AUGMENTATIONS,
    AugmentationSetting,
    validate_bounds,
    validated_params,
)


@dataclass(frozen=True)
class OptimizerConfig:
    name: str
    lr: float
    weight_decay: float
    momentum: float


@dataclass(frozen=True)
class SchedulerConfig:
    name: str
    t_max: int | None
    step_size: int | None
    gamma: float


@dataclass(frozen=True)
class EarlyStoppingConfig:
    enabled: bool
    patience: int
    min_delta: float
    monitor: str


@dataclass(frozen=True)
class TrainConfig:
    path: Path
    display: str
    model: str
    model_entry: ModelEntry
    seed: int
    input_height: int
    input_width: int
    batch_size: int
    num_workers: int
    augmentations: tuple[AugmentationSetting, ...]
    optimizer: OptimizerConfig
    scheduler: SchedulerConfig
    epochs: int
    early_stopping: EarlyStoppingConfig
    class_weight: str
    device: str
    fingerprint: str
    model_manifest_fingerprint: str
    raw: dict[str, Any]


def _parse_augmentations(view: ConfigView) -> tuple[AugmentationSetting, ...]:
    child = view.mapping("data").mapping("augmentation")
    settings: list[AugmentationSetting] = []
    for name, item in child.data.items():
        if not isinstance(name, str) or name not in AUGMENTATIONS:
            raise ConfigError(
                child.source,
                f"data.augmentation.{name}",
                f"未知增强 {name!r}（已注册：{', '.join(AUGMENTATIONS.names())}）",
            )
        augmentation = AUGMENTATIONS.get(name)
        entry = ConfigView(item, source=child.source, path=f"data.augmentation.{name}")
        entry.check_keys(("enabled", "params"), required=("enabled",))
        enabled = entry.boolean("enabled")
        raw_params = entry.mapping("params", required=False, default={})
        params = validated_params(
            augmentation,
            raw_params.data,
            source=child.source,
            field=f"data.augmentation.{name}.params",
        )
        validate_bounds(
            augmentation,
            params,
            source=child.source,
            field=f"data.augmentation.{name}.params",
        )
        settings.append(AugmentationSetting(name=name, enabled=enabled, params=params))
    return tuple(settings)


def _parse_optimizer(view: ConfigView) -> OptimizerConfig:
    child = view.mapping("optimizer")
    name = child.enum("name", ("adamw", "sgd"))
    if name == "adamw":
        child.check_keys(
            ("name", "lr", "weight_decay"),
            required=("name", "lr", "weight_decay"),
        )
        lr = child.number("lr", minimum=0.0)
        if lr <= 0:
            raise ConfigError(view.source, "optimizer.lr", "学习率必须大于 0")
        return OptimizerConfig(
            name=name,
            lr=lr,
            weight_decay=child.number("weight_decay", minimum=0.0),
            momentum=0.0,
        )
    child.check_keys(
        ("name", "lr", "weight_decay", "momentum"),
        required=("name", "lr", "weight_decay", "momentum"),
    )
    lr = child.number("lr", minimum=0.0)
    if lr <= 0:
        raise ConfigError(view.source, "optimizer.lr", "学习率必须大于 0")
    return OptimizerConfig(
        name=name,
        lr=lr,
        weight_decay=child.number("weight_decay", minimum=0.0),
        momentum=child.number("momentum", minimum=0.0),
    )


def _parse_scheduler(view: ConfigView) -> SchedulerConfig:
    child = view.mapping("scheduler")
    name = child.enum("name", ("none", "cosine", "step"))
    if name == "none":
        child.check_keys(("name",), required=("name",))
        return SchedulerConfig(name=name, t_max=None, step_size=None, gamma=1.0)
    if name == "cosine":
        child.check_keys(("name", "t_max"), required=("name", "t_max"))
        return SchedulerConfig(
            name=name,
            t_max=child.integer("t_max", minimum=1),
            step_size=None,
            gamma=1.0,
        )
    child.check_keys(
        ("name", "step_size", "gamma"),
        required=("name", "step_size", "gamma"),
    )
    gamma = child.number("gamma", minimum=0.0, maximum=1.0)
    if gamma <= 0:
        raise ConfigError(view.source, "scheduler.gamma", "gamma 必须大于 0")
    return SchedulerConfig(
        name=name,
        t_max=None,
        step_size=child.integer("step_size", minimum=1),
        gamma=gamma,
    )


def load_train_config(
    path: Path,
    project_root: Path,
    *,
    models_manifest_path: Path | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> TrainConfig:
    project_root = Path(project_root).resolve()
    config_path = Path(path)
    if not config_path.is_absolute():
        config_path = (project_root / config_path).resolve()
    display = display_path(config_path, project_root)
    raw = load_yaml_mapping(config_path, label=display)
    raw = copy.deepcopy(raw)
    if overrides:
        _apply_overrides(raw, overrides, display)
    manifest: ModelManifest = load_models_manifest(project_root, models_manifest_path)
    view = ConfigView(raw, source=display)
    view.check_keys(
        (
            "format_version",
            "model",
            "seed",
            "input",
            "data",
            "optimizer",
            "scheduler",
            "epochs",
            "early_stopping",
            "loss",
            "device",
        ),
        required=(
            "format_version",
            "model",
            "seed",
            "input",
            "data",
            "optimizer",
            "scheduler",
            "epochs",
            "early_stopping",
            "loss",
            "device",
        ),
    )
    version = view.integer("format_version", minimum=1)
    if version != 1:
        raise ConfigError(display, "format_version", f"只支持格式版本 1，实际为 {version}")
    model_name = view.string("model")
    model_entry = require_enabled_model(manifest, model_name)
    try:
        validate_model_entry(model_entry)
    except ModelError as exc:
        raise ConfigError(
            manifest.display,
            f"models.{model_name}.params",
            str(exc),
        ) from exc
    seed = view.integer("seed", minimum=0)
    input_view = view.mapping("input")
    input_view.check_keys(
        ("height", "width"),
        required=("height", "width"),
    )
    input_height = input_view.integer("height", minimum=1)
    input_width = input_view.integer("width", minimum=1)
    data_view = view.mapping("data")
    data_view.check_keys(
        ("batch_size", "num_workers", "augmentation"),
        required=("batch_size", "num_workers", "augmentation"),
    )
    batch_size = data_view.integer("batch_size", minimum=1)
    num_workers = data_view.integer("num_workers", minimum=0)
    augmentations = _parse_augmentations(view)
    optimizer = _parse_optimizer(view)
    scheduler = _parse_scheduler(view)
    epochs = view.integer("epochs", minimum=1)
    early_view = view.mapping("early_stopping")
    early_view.check_keys(
        ("enabled", "patience", "min_delta", "monitor"),
        required=("enabled", "patience", "min_delta", "monitor"),
    )
    early_stopping = EarlyStoppingConfig(
        enabled=early_view.boolean("enabled"),
        patience=early_view.integer("patience", minimum=1),
        min_delta=early_view.number("min_delta", minimum=0.0),
        monitor=early_view.enum("monitor", ("val_loss",)),
    )
    loss_view = view.mapping("loss")
    loss_view.check_keys(("class_weight",), required=("class_weight",))
    class_weight = loss_view.enum("class_weight", ("none", "balanced"))
    device = view.enum("device", ("auto", "cpu", "cuda"))

    effective: dict[str, Any] = {
        "format_version": version,
        "model": model_name,
        "seed": seed,
        "input": {"height": input_height, "width": input_width},
        "data": {
            "batch_size": batch_size,
            "num_workers": num_workers,
            "augmentation": {
                setting.name: {
                    "enabled": setting.enabled,
                    "params": dict(setting.params),
                }
                for setting in augmentations
            },
        },
        "optimizer": {
            "name": optimizer.name,
            "lr": optimizer.lr,
            "weight_decay": optimizer.weight_decay,
            **({"momentum": optimizer.momentum} if optimizer.name == "sgd" else {}),
        },
        "scheduler": {
            "name": scheduler.name,
            **({"t_max": scheduler.t_max} if scheduler.name == "cosine" else {}),
            **(
                {"step_size": scheduler.step_size, "gamma": scheduler.gamma}
                if scheduler.name == "step"
                else {}
            ),
        },
        "epochs": epochs,
        "early_stopping": {
            "enabled": early_stopping.enabled,
            "patience": early_stopping.patience,
            "min_delta": early_stopping.min_delta,
            "monitor": early_stopping.monitor,
        },
        "loss": {"class_weight": class_weight},
        "device": device,
    }
    return TrainConfig(
        path=config_path,
        display=display,
        model=model_name,
        model_entry=model_entry,
        seed=seed,
        input_height=input_height,
        input_width=input_width,
        batch_size=batch_size,
        num_workers=num_workers,
        augmentations=augmentations,
        optimizer=optimizer,
        scheduler=scheduler,
        epochs=epochs,
        early_stopping=early_stopping,
        class_weight=class_weight,
        device=device,
        fingerprint=config_fingerprint(effective),
        model_manifest_fingerprint=manifest.fingerprint,
        raw=effective,
    )


def _apply_overrides(raw: dict[str, Any], overrides: Mapping[str, Any], display: str) -> None:
    mapping = {
        "epochs": ("epochs",),
        "batch_size": ("data", "batch_size"),
        "num_workers": ("data", "num_workers"),
        "lr": ("optimizer", "lr"),
        "seed": ("seed",),
        "device": ("device",),
    }
    for override_name, path in mapping.items():
        value = overrides.get(override_name)
        if value is None:
            continue
        target = raw
        for key in path[:-1]:
            if not isinstance(target.get(key), dict):
                raise ConfigError(display, ".".join(path), "覆盖命令行参数时找不到对应配置段")
            target = target[key]
        target[path[-1]] = value
    for dimension in ("height", "width"):
        value = overrides.get(f"input_{dimension}")
        if value is None:
            continue
        section = raw.get("input")
        if not isinstance(section, dict):
            raise ConfigError(display, f"input.{dimension}", "覆盖命令行参数时找不到 input 配置段")
        section[dimension] = value
