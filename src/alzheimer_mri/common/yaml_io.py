"""Strict YAML I/O shared by every configuration loader."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml
from yaml.nodes import MappingNode

from alzheimer_mri.common.errors import ConfigError


class _DuplicateKeyError(Exception):
    def __init__(self, key: str, line: int) -> None:
        self.key = key
        self.line = line
        super().__init__(key)


class _StrictLoader(yaml.SafeLoader):
    pass


# YAML 1.1 treats yes/no/on/off as booleans. Keep only true/false, so a
# mistyped boolean in a config surfaces as a type error instead of a surprise.
_BOOL_TAG = "tag:yaml.org,2002:bool"
_TIMESTAMP_TAG = "tag:yaml.org,2002:timestamp"
_StrictLoader.yaml_implicit_resolvers = {
    key: [(tag, regexp) for tag, regexp in resolvers if tag not in {_BOOL_TAG, _TIMESTAMP_TAG}]
    for key, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()
}
_StrictLoader.add_implicit_resolver(
    _BOOL_TAG,
    re.compile(r"^(?:true|True|TRUE|false|False|FALSE)$"),
    list("tTfF"),
)


def _construct_mapping(self: _StrictLoader, node: MappingNode, deep: bool = False) -> dict:
    if not isinstance(node, MappingNode):
        raise yaml.constructor.ConstructorError(
            None, None, f"expected a mapping node, got {node.id}", node.start_mark
        )
    self.flatten_mapping(node)
    seen: set[Any] = set()
    for key_node, _ in node.value:
        key = self.construct_object(key_node, deep=deep)
        if key in seen:
            raise _DuplicateKeyError(str(key), key_node.start_mark.line + 1)
        seen.add(key)
    return yaml.SafeLoader.construct_mapping(self, node, deep)


_StrictLoader.construct_mapping = _construct_mapping  # type: ignore[method-assign]


def load_yaml_mapping(path: Path, *, label: str | None = None) -> dict[str, Any]:
    """Load a YAML file that must contain a mapping with unique keys."""

    display = label or str(path)
    try:
        text = Path(path).read_text(encoding="utf-8-sig")
    except FileNotFoundError as exc:
        raise ConfigError(display, "", "配置文件不存在") from exc
    try:
        loaded = yaml.load(text, Loader=_StrictLoader)
    except _DuplicateKeyError as exc:
        raise ConfigError(display, exc.key, f"重复键（第 {exc.line} 行）") from exc
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        detail = getattr(exc, "problem", None) or str(exc)
        suffix = f"（第 {mark.line + 1} 行）" if mark is not None else ""
        raise ConfigError(display, "", f"YAML 语法错误{suffix}: {detail}") from exc
    if loaded is None:
        raise ConfigError(display, "", "配置为空，应为映射")
    if not isinstance(loaded, dict):
        raise ConfigError(display, "", f"顶层应为映射，实际为 {type(loaded).__name__}")
    return loaded


def dump_yaml_text(data: Any) -> str:
    return yaml.safe_dump(
        data,
        allow_unicode=True,
        sort_keys=False,
        default_flow_style=False,
    )


def write_yaml_file(path: Path, data: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dump_yaml_text(data), encoding="utf-8")
