"""A small strict-schema helper for nested configuration mappings."""

from __future__ import annotations

import difflib
from collections.abc import Mapping, Sequence
from typing import Any

from alzheimer_mri.common.errors import ConfigError


def _suggestion(value: str, choices: Sequence[str]) -> str:
    matches = difflib.get_close_matches(value, list(choices), n=1, cutoff=0.55)
    return f"，是不是想写 {matches[0]!r}？" if matches else ""


class ConfigView:
    """Validate a mapping while keeping errors tied to file and field paths."""

    def __init__(self, data: Any, *, source: str, path: str = "") -> None:
        if not isinstance(data, Mapping):
            where = path or "<root>"
            raise ConfigError(source, where, f"应为映射，实际为 {type(data).__name__}")
        self.data: Mapping[str, Any] = data
        self.source = source
        self.path = path

    def field(self, key: str) -> str:
        return f"{self.path}.{key}" if self.path else key

    def check_keys(
        self,
        allowed: Sequence[str],
        *,
        required: Sequence[str] = (),
    ) -> None:
        allowed_set = set(allowed)
        unknown = [key for key in self.data if key not in allowed_set]
        if unknown:
            key = str(unknown[0])
            raise ConfigError(
                self.source,
                self.field(key),
                f"未知字段{_suggestion(key, allowed)}",
            )
        missing = [key for key in required if key not in self.data]
        if missing:
            raise ConfigError(self.source, self.field(missing[0]), "缺少必填字段")

    def _get(self, key: str, *, required: bool, default: Any) -> Any:
        if key not in self.data:
            if required:
                raise ConfigError(self.source, self.field(key), "缺少必填字段")
            return default
        return self.data[key]

    def mapping(
        self,
        key: str,
        *,
        required: bool = True,
        default: Any = None,
    ) -> ConfigView:
        value = self._get(key, required=required, default=default)
        if not isinstance(value, Mapping):
            raise ConfigError(
                self.source,
                self.field(key),
                f"应为映射，实际为 {type(value).__name__}",
            )
        return ConfigView(value, source=self.source, path=self.field(key))

    def list(self, key: str, *, required: bool = True, default: Any = None) -> list[Any]:
        value = self._get(key, required=required, default=default)
        if not isinstance(value, list):
            raise ConfigError(
                self.source,
                self.field(key),
                f"应为列表，实际为 {type(value).__name__}",
            )
        return value

    def string(
        self,
        key: str,
        *,
        required: bool = True,
        default: Any = None,
        allow_empty: bool = False,
    ) -> str:
        value = self._get(key, required=required, default=default)
        if not isinstance(value, str):
            raise ConfigError(
                self.source,
                self.field(key),
                f"应为字符串，实际为 {type(value).__name__}（值 {value!r}）",
            )
        if not allow_empty and not value.strip():
            raise ConfigError(self.source, self.field(key), "不能为空字符串")
        return value

    def boolean(self, key: str, *, required: bool = True, default: Any = None) -> bool:
        value = self._get(key, required=required, default=default)
        if not isinstance(value, bool):
            raise ConfigError(
                self.source,
                self.field(key),
                f"应为布尔值 true/false，实际为 {type(value).__name__}（值 {value!r}）",
            )
        return value

    def integer(
        self,
        key: str,
        *,
        required: bool = True,
        default: Any = None,
        minimum: int | None = None,
    ) -> int:
        value = self._get(key, required=required, default=default)
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(
                self.source,
                self.field(key),
                f"应为整数，实际为 {type(value).__name__}（值 {value!r}）",
            )
        if minimum is not None and value < minimum:
            raise ConfigError(self.source, self.field(key), f"应不小于 {minimum}，实际为 {value}")
        return value

    def number(
        self,
        key: str,
        *,
        required: bool = True,
        default: Any = None,
        minimum: float | None = None,
        maximum: float | None = None,
    ) -> float:
        value = self._get(key, required=required, default=default)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(
                self.source,
                self.field(key),
                f"应为数值，实际为 {type(value).__name__}（值 {value!r}）",
            )
        number = float(value)
        if minimum is not None and number < minimum:
            raise ConfigError(self.source, self.field(key), f"应不小于 {minimum}，实际为 {number}")
        if maximum is not None and number > maximum:
            raise ConfigError(self.source, self.field(key), f"应不大于 {maximum}，实际为 {number}")
        return number

    def enum(
        self,
        key: str,
        choices: Sequence[str],
        *,
        required: bool = True,
        default: Any = None,
    ) -> str:
        value = self.string(key, required=required, default=default)
        if value not in choices:
            choices_text = ", ".join(choices)
            raise ConfigError(
                self.source,
                self.field(key),
                f"未知取值 {value!r}（可选：{choices_text}）{_suggestion(value, choices)}",
            )
        return value
