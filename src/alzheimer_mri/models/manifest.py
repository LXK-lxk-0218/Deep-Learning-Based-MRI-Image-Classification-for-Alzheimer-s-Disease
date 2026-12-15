"""Strict model manifest loading."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from alzheimer_mri.common.errors import ConfigError
from alzheimer_mri.common.fingerprint import config_fingerprint
from alzheimer_mri.common.paths import (
    display_path,
    resolve_project_path,
)
from alzheimer_mri.common.schema import ConfigView
from alzheimer_mri.common.yaml_io import load_yaml_mapping


@dataclass(frozen=True)
class ModelEntry:
    name: str
    enabled: bool
    module: str
    weights: str | None
    params: dict[str, Any]
    input_channels: int
    normalization: str
    recommended_train_config: str


@dataclass(frozen=True)
class ModelManifest:
    path: Path
    display: str
    entries: dict[str, ModelEntry]
    fingerprint: str
    raw: dict[str, Any]


def load_models_manifest(
    project_root: Path,
    path: Path | None = None,
) -> ModelManifest:
    project_root = Path(project_root).resolve()
    config_path = (
        resolve_project_path(project_root, path)
        if path is not None
        else (project_root / "configs" / "models.yaml").resolve()
    )
    display = display_path(config_path, project_root)
    raw = load_yaml_mapping(config_path, label=display)
    view = ConfigView(raw, source=display)
    view.check_keys(("format_version", "models"), required=("format_version", "models"))
    version = view.integer("format_version", minimum=1)
    if version != 1:
        raise ConfigError(display, "format_version", f"只支持格式版本 1，实际为 {version}")
    models_view = view.mapping("models")
    if not models_view.data:
        raise ConfigError(display, "models", "至少需要配置一个模型")
    entries: dict[str, ModelEntry] = {}
    for name, item in models_view.data.items():
        if not isinstance(name, str) or not name.strip():
            raise ConfigError(display, "models", "模型名必须是非空字符串")
        entry = ConfigView(item, source=display, path=f"models.{name}")
        entry.check_keys(
            (
                "enabled",
                "module",
                "weights",
                "params",
                "input",
                "recommended_train_config",
            ),
            required=("enabled", "module", "input", "recommended_train_config"),
        )
        input_view = entry.mapping("input")
        input_view.check_keys(
            ("channels", "normalization"),
            required=("channels", "normalization"),
        )
        weights: str | None = None
        if "weights" in entry.data:
            raw_weights = entry.data["weights"]
            if raw_weights is not None:
                if not isinstance(raw_weights, str) or not raw_weights.strip():
                    raise ConfigError(
                        display,
                        f"models.{name}.weights",
                        "应为 null 或非空字符串",
                    )
                weights = raw_weights
        params_view = entry.mapping("params", required=False, default={})
        recommended = entry.string("recommended_train_config")
        recommended_path = resolve_project_path(project_root, recommended)
        if not recommended_path.is_file():
            raise ConfigError(
                display,
                f"models.{name}.recommended_train_config",
                f"推荐训练配置不存在：{recommended_path}",
            )
        entries[name] = ModelEntry(
            name=name,
            enabled=entry.boolean("enabled"),
            module=entry.string("module"),
            weights=weights,
            params=dict(params_view.data),
            input_channels=input_view.integer("channels", minimum=1),
            normalization=input_view.enum("normalization", ("dataset_zscore",)),
            recommended_train_config=recommended,
        )
    effective = {
        "format_version": version,
        "models": {
            name: {
                "enabled": entry.enabled,
                "module": entry.module,
                "weights": entry.weights,
                "params": entry.params,
                "input": {
                    "channels": entry.input_channels,
                    "normalization": entry.normalization,
                },
                "recommended_train_config": entry.recommended_train_config,
            }
            for name, entry in sorted(entries.items())
        },
    }
    return ModelManifest(
        path=config_path,
        display=display,
        entries=entries,
        fingerprint=config_fingerprint(effective),
        raw=effective,
    )


def require_enabled_model(manifest: ModelManifest, name: str) -> ModelEntry:
    if name not in manifest.entries:
        raise ConfigError(
            manifest.display,
            "models",
            f"未知模型 {name!r}；已配置：{', '.join(sorted(manifest.entries))}",
        )
    entry = manifest.entries[name]
    if not entry.enabled:
        raise ConfigError(
            manifest.display,
            f"models.{name}.enabled",
            "模型已停用，不能用于训练",
        )
    return entry
