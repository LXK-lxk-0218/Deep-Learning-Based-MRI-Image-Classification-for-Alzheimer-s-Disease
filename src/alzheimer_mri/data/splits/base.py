"""Split contracts and deterministic count allocation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Protocol

from alzheimer_mri.common.errors import DataError


class SplitStrategy(Protocol):
    name: str
    requires_source_split: bool

    def assign(
        self,
        rows: Sequence[Mapping[str, Any]],
        *,
        ratios: Mapping[str, float],
        seed: int,
        split_names: Sequence[str],
    ) -> list[str]: ...


def allocate_counts(
    total: int,
    split_names: Sequence[str],
    ratios: Mapping[str, float],
) -> dict[str, int]:
    """Allocate enough items for every split when possible, using proportions."""

    if total < 0:
        raise DataError("样本数量不能为负数")
    count = len(split_names)
    if count == 0:
        raise DataError("至少需要一个划分")
    if total < count:
        by_ratio = sorted(split_names, key=lambda name: ratios[name], reverse=True)
        return {name: 1 if name in set(by_ratio[:total]) else 0 for name in split_names}
    counts = {name: 1 for name in split_names}
    remaining = total - count
    quotas = {name: remaining * ratios[name] for name in split_names}
    floors = {name: int(quotas[name]) for name in split_names}
    for name in split_names:
        counts[name] += floors[name]
    leftover = remaining - sum(floors.values())
    remainders = sorted(
        split_names,
        key=lambda name: (quotas[name] - floors[name], split_names.index(name)),
        reverse=True,
    )
    for index in range(leftover):
        counts[remainders[index % count]] += 1
    return counts
