"""Read-only checks and their shared data contracts."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar

from alzheimer_mri.common.schema import ConfigView


@dataclass(frozen=True)
class Finding:
    level: str
    code: str
    message: str
    sample_paths: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class CheckSettings:
    name: str
    enabled: bool
    params: Mapping[str, Any]


class Check(ABC):
    name: ClassVar[str]
    fields: ClassVar[tuple[str, ...]]
    defaults: ClassVar[Mapping[str, Any]] = {}

    @abstractmethod
    def run(
        self,
        rows: Sequence[Mapping[str, Any]],
        params: Mapping[str, Any],
        context: Mapping[str, Any],
    ) -> list[Finding]:
        raise NotImplementedError


def validated_params(
    check: Check,
    raw_params: Mapping[str, Any],
    *,
    source: str,
    field: str,
) -> dict[str, Any]:
    view = ConfigView(raw_params, source=source, path=field)
    view.check_keys(tuple(check.defaults))
    effective = dict(check.defaults)
    for key, default in check.defaults.items():
        if key not in view.data:
            continue
        if isinstance(default, bool):
            effective[key] = view.boolean(key)
        elif isinstance(default, int):
            effective[key] = view.integer(key)
        elif isinstance(default, float):
            effective[key] = view.number(key)
        elif isinstance(default, str):
            effective[key] = view.string(key)
        else:
            effective[key] = view.data[key]
    return effective
