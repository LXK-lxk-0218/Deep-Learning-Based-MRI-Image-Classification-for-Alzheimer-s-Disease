"""Strict dataset configuration and exclusion-list loading."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from alzheimer_mri.common.errors import ConfigError
from alzheimer_mri.common.fingerprint import config_fingerprint
from alzheimer_mri.common.paths import display_path, resolve_project_path
from alzheimer_mri.common.schema import ConfigView
from alzheimer_mri.common.yaml_io import load_yaml_mapping
from alzheimer_mri.data.checks import CHECKS, CheckSettings, validated_params
from alzheimer_mri.data.layouts import LAYOUTS
from alzheimer_mri.data.splits import SPLITS

_SPLIT_NAMES = ("train", "val", "test")
_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

SPLIT_NAMES = _SPLIT_NAMES


@dataclass(frozen=True)
class ClassDef:
    name: str
    label: int


@dataclass(frozen=True)
class ImageConfig:
    extensions: tuple[str, ...]
    channels: int
    height: int
    width: int


@dataclass(frozen=True)
class LayoutConfig:
    kind: str
    split_dirs: dict[str, str]
    filename_prefixes: dict[str, str]
    provides_splits: bool
    uses_filename_prefixes: bool


@dataclass(frozen=True)
class SplitConfig:
    method: str
    seed: int
    ratios: dict[str, float]
    requires_source_split: bool


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    description: str
    root: Path
    raw_root: str
    processed_root: Path
    raw_processed_root: str
    config_path: Path
    config_display: str
    layout: LayoutConfig
    classes: tuple[ClassDef, ...]
    image: ImageConfig
    split: SplitConfig
    checks: tuple[CheckSettings, ...]
    exclude_path: Path
    exclude_display: str
    provenance: dict[str, Any]
    fingerprint: str
    raw: dict[str, Any]

    @property
    def class_labels(self) -> dict[str, int]:
        return {item.name: item.label for item in self.classes}

    @property
    def class_names(self) -> tuple[str, ...]:
        return tuple(item.name for item in self.classes)


def dataset_config_path(project_root: Path, name: str) -> Path:
    return project_root / "configs" / "datasets" / name / "dataset.yaml"


def _parse_classes(view: ConfigView) -> tuple[ClassDef, ...]:
    raw_classes = view.list("classes")
    classes: list[ClassDef] = []
    for index, item in enumerate(raw_classes):
        child = ConfigView(item, source=view.source, path=f"classes[{index}]")
        child.check_keys(("name", "label"), required=("name", "label"))
        classes.append(
            ClassDef(
                name=child.string("name"),
                label=child.integer("label", minimum=0),
            )
        )
    if len(classes) < 3:
        raise ConfigError(view.source, "classes", "至少需要 3 个类别")
    names = [item.name for item in classes]
    labels = [item.label for item in classes]
    if len(set(names)) != len(names):
        raise ConfigError(view.source, "classes", "类别名不能重复")
    if len(set(labels)) != len(labels):
        raise ConfigError(view.source, "classes", "label 不能重复")
    if sorted(labels) != list(range(len(classes))):
        raise ConfigError(view.source, "classes", "label 必须是从 0 开始连续整数")
    return tuple(sorted(classes, key=lambda item: item.label))


def _parse_image(view: ConfigView) -> ImageConfig:
    child = view.mapping("image")
    child.check_keys(
        ("extensions", "channels", "height", "width"),
        required=("extensions", "channels", "height", "width"),
    )
    raw_extensions = child.list("extensions")
    if not raw_extensions:
        raise ConfigError(view.source, "image.extensions", "至少需要一个扩展名")
    extensions: list[str] = []
    for index, value in enumerate(raw_extensions):
        if not isinstance(value, str) or not value.startswith(".") or len(value) < 2:
            raise ConfigError(
                view.source,
                f"image.extensions[{index}]",
                "扩展名应为以 . 开头的字符串，例如 .jpg",
            )
        extensions.append(value.lower())
    if len(set(extensions)) != len(extensions):
        raise ConfigError(view.source, "image.extensions", "扩展名不能重复")
    channels = child.integer("channels", minimum=1)
    if channels not in {1, 3}:
        raise ConfigError(view.source, "image.channels", "当前仅支持 1 或 3 通道")
    return ImageConfig(
        extensions=tuple(extensions),
        channels=channels,
        height=child.integer("height", minimum=1),
        width=child.integer("width", minimum=1),
    )


def _parse_split(view: ConfigView) -> SplitConfig:
    child = view.mapping("split")
    child.check_keys(
        ("method", "seed", "ratios"),
        required=("method", "seed", "ratios"),
    )
    method = child.enum("method", SPLITS.names())
    strategy = SPLITS.get(method)
    ratios_view = child.mapping("ratios")
    if set(ratios_view.data) != set(_SPLIT_NAMES):
        raise ConfigError(
            view.source,
            "split.ratios",
            f"必须且只能包含 {', '.join(_SPLIT_NAMES)}",
        )
    ratios: dict[str, float] = {}
    for name in _SPLIT_NAMES:
        ratio = ratios_view.number(name)
        if not 0 < ratio < 1:
            raise ConfigError(view.source, f"split.ratios.{name}", "比例应在 0 与 1 之间")
        ratios[name] = ratio
    total = sum(ratios.values())
    if abs(total - 1.0) > 1e-6:
        raise ConfigError(
            view.source,
            "split.ratios",
            f"比例之和应为 1，实际为 {total:.6f}",
        )
    return SplitConfig(
        method=method,
        seed=child.integer("seed", minimum=0),
        ratios=ratios,
        requires_source_split=strategy.requires_source_split,
    )


def _parse_layout(
    view: ConfigView,
    *,
    ratios: Mapping[str, float],
    class_labels: Mapping[str, int],
    requires_source_split: bool,
) -> LayoutConfig:
    child = view.mapping("layout")
    kind = child.enum("type", LAYOUTS.names())
    layout = LAYOUTS.get(kind)
    child.check_keys(("type", "split_dirs", "filename_prefixes"), required=("type",))
    split_dirs: dict[str, str] = {}
    if layout.provides_splits:
        split_dirs_view = child.mapping("split_dirs")
        for split_name, directory in split_dirs_view.data.items():
            if not isinstance(split_name, str) or not isinstance(directory, str):
                raise ConfigError(view.source, "layout.split_dirs", "划分名和目录名都必须是字符串")
            split_dirs[split_name] = directory
        if set(split_dirs) != set(ratios):
            raise ConfigError(
                view.source,
                "layout.split_dirs",
                f"划分键必须与 split.ratios 一致：{', '.join(ratios)}",
            )
        if not all(value.strip() for value in split_dirs.values()):
            raise ConfigError(view.source, "layout.split_dirs", "目录名不能为空")
    else:
        split_dirs_view = child.mapping("split_dirs", required=False, default={})
        if split_dirs_view.data:
            raise ConfigError(
                view.source,
                "layout.split_dirs",
                f"布局 {kind} 不读取划分目录，split_dirs 必须为空",
            )

    prefixes: dict[str, str] = {}
    if layout.uses_filename_prefixes:
        prefixes_view = child.mapping("filename_prefixes")
        if not prefixes_view.data:
            raise ConfigError(view.source, "layout.filename_prefixes", "不能为空")
        for prefix, class_name in prefixes_view.data.items():
            if not isinstance(prefix, str) or not isinstance(class_name, str):
                raise ConfigError(
                    view.source,
                    "layout.filename_prefixes",
                    "前缀和类别名都必须是字符串",
                )
            if not prefix.strip():
                raise ConfigError(view.source, "layout.filename_prefixes", "前缀不能为空")
            if class_name not in class_labels:
                raise ConfigError(
                    view.source,
                    f"layout.filename_prefixes.{prefix}",
                    f"未知类别 {class_name!r}",
                )
            prefixes[prefix.lower()] = class_name
    else:
        prefixes_view = child.mapping("filename_prefixes", required=False, default={})
        if prefixes_view.data:
            raise ConfigError(
                view.source,
                "layout.filename_prefixes",
                f"布局 {kind} 不按文件名分类，filename_prefixes 必须为空",
            )

    if requires_source_split and not layout.provides_splits:
        raise ConfigError(
            view.source,
            "split.method",
            "source 划分要求 layout 提供 train/val/test 目录；"
            "请改用 split_folder/split_filename 或改为 random/stratified",
        )

    return LayoutConfig(
        kind=kind,
        split_dirs=split_dirs,
        filename_prefixes=prefixes,
        provides_splits=layout.provides_splits,
        uses_filename_prefixes=layout.uses_filename_prefixes,
    )


def _parse_checks(view: ConfigView) -> tuple[CheckSettings, ...]:
    child = view.mapping("checks")
    if not child.data:
        raise ConfigError(view.source, "checks", "至少需要配置一项检查")
    settings: list[CheckSettings] = []
    for name, item in child.data.items():
        if not isinstance(name, str) or name not in CHECKS:
            raise ConfigError(
                view.source,
                f"checks.{name}",
                f"未知检查项 {name!r}（已注册：{', '.join(CHECKS.names())}）",
            )
        check = CHECKS.get(name)
        entry = ConfigView(item, source=view.source, path=f"checks.{name}")
        entry.check_keys(("enabled", "params"), required=("enabled",))
        enabled = entry.boolean("enabled")
        raw_params = entry.mapping("params", required=False, default={})
        params = validated_params(
            check,
            raw_params.data,
            source=view.source,
            field=f"checks.{name}.params",
        )
        settings.append(CheckSettings(name=name, enabled=enabled, params=params))
    if sum(1 for setting in settings if setting.enabled) < 4:
        raise ConfigError(
            view.source,
            "checks",
            "至少需要启用 4 项检查；请显式保留 readable、known_class、duplicate 等检查",
        )
    return tuple(settings)


def _parse_provenance(view: ConfigView) -> dict[str, Any]:
    child = view.mapping("provenance")
    child.check_keys(
        ("source_url", "license", "archive_sha256", "note"),
        required=("source_url", "license", "archive_sha256"),
    )
    digest = child.string("archive_sha256").lower()
    if not _SHA256_RE.match(digest):
        raise ConfigError(
            view.source,
            "provenance.archive_sha256",
            "应为 64 位十六进制 SHA-256",
        )
    provenance: dict[str, Any] = {
        "source_url": child.string("source_url"),
        "license": child.string("license"),
        "archive_sha256": digest,
    }
    if "note" in child.data:
        provenance["note"] = child.string("note")
    return provenance


def load_dataset_config(config_path: Path, project_root: Path) -> DatasetConfig:
    config_path = Path(config_path).resolve()
    project_root = Path(project_root).resolve()
    display = display_path(config_path, project_root)
    raw = load_yaml_mapping(config_path, label=display)
    view = ConfigView(raw, source=display)
    view.check_keys(
        (
            "format_version",
            "name",
            "description",
            "root",
            "processed_root",
            "layout",
            "classes",
            "image",
            "split",
            "checks",
            "exclude",
            "provenance",
        ),
        required=(
            "format_version",
            "name",
            "description",
            "root",
            "processed_root",
            "layout",
            "classes",
            "image",
            "split",
            "checks",
            "exclude",
            "provenance",
        ),
    )
    version = view.integer("format_version", minimum=1)
    if version != 1:
        raise ConfigError(display, "format_version", f"只支持格式版本 1，实际为 {version}")
    name = view.string("name")
    if not _NAME_RE.match(name):
        raise ConfigError(display, "name", "只允许小写字母、数字、下划线和连字符")
    description = view.string("description")
    raw_root = view.string("root")
    raw_processed = view.string("processed_root")
    root = resolve_project_path(project_root, raw_root)
    if not root.is_dir():
        raise ConfigError(display, "root", f"原始数据目录不存在：{root}")
    processed_root = resolve_project_path(project_root, raw_processed)

    classes = _parse_classes(view)
    class_labels = {item.name: item.label for item in classes}
    image = _parse_image(view)
    split = _parse_split(view)
    layout = _parse_layout(
        view,
        ratios=split.ratios,
        class_labels=class_labels,
        requires_source_split=split.requires_source_split,
    )
    checks = _parse_checks(view)
    exclude_raw = view.string("exclude")
    exclude_path = Path(exclude_raw)
    if not exclude_path.is_absolute():
        exclude_path = (config_path.parent / exclude_path).resolve()
    if not exclude_path.is_file():
        raise ConfigError(display, "exclude", f"剔除清单不存在：{exclude_path}")
    proc_raw = view.string("processed_root")
    provenance = _parse_provenance(view)

    effective_config: dict[str, Any] = {
        "format_version": version,
        "name": name,
        "description": description,
        "root": raw_root,
        "processed_root": proc_raw,
        "layout": {
            "type": layout.kind,
            "split_dirs": layout.split_dirs,
            "filename_prefixes": layout.filename_prefixes,
        },
        "classes": [{"name": item.name, "label": item.label} for item in classes],
        "image": {
            "extensions": list(image.extensions),
            "channels": image.channels,
            "height": image.height,
            "width": image.width,
        },
        "split": {
            "method": split.method,
            "seed": split.seed,
            "ratios": dict(split.ratios),
        },
        "checks": [
            {
                "name": setting.name,
                "enabled": setting.enabled,
                "params": dict(setting.params),
            }
            for setting in checks
        ],
        "exclude": exclude_raw,
        "provenance": provenance,
    }
    return DatasetConfig(
        name=name,
        description=description,
        root=root,
        raw_root=raw_root,
        processed_root=processed_root,
        raw_processed_root=raw_processed,
        config_path=config_path,
        config_display=display,
        layout=layout,
        classes=classes,
        image=image,
        split=split,
        checks=checks,
        exclude_path=exclude_path,
        exclude_display=display_path(exclude_path, project_root),
        provenance=provenance,
        fingerprint=config_fingerprint(effective_config),
        raw=effective_config,
    )


@dataclass(frozen=True)
class ExcludeEntry:
    path: str
    reason: str


def _relative_posix_path(value: str, *, source: str, field: str) -> str:
    pure = PurePosixPath(value)
    if pure.is_absolute() or ".." in pure.parts or not pure.parts:
        raise ConfigError(source, field, "必须是数据根目录下的相对 POSIX 路径")
    return pure.as_posix()


def load_exclude_list(path: Path, *, label: str | None = None) -> tuple[ExcludeEntry, ...]:
    path = Path(path)
    display = label or path.as_posix()
    raw = load_yaml_mapping(path, label=display)
    view = ConfigView(raw, source=display)
    view.check_keys(("format_version", "exclude"), required=("format_version", "exclude"))
    version = view.integer("format_version", minimum=1)
    if version != 1:
        raise ConfigError(display, "format_version", f"只支持格式版本 1，实际为 {version}")
    items = view.list("exclude")
    entries: list[ExcludeEntry] = []
    seen: set[str] = set()
    for index, item in enumerate(items):
        child = ConfigView(item, source=display, path=f"exclude[{index}]")
        child.check_keys(("path", "reason"), required=("path", "reason"))
        rel = _relative_posix_path(
            child.string("path"),
            source=display,
            field=f"exclude[{index}].path",
        )
        if rel in seen:
            raise ConfigError(display, f"exclude[{index}].path", f"重复的剔除路径：{rel}")
        seen.add(rel)
        entries.append(ExcludeEntry(path=rel, reason=child.string("reason")))
    return tuple(entries)
