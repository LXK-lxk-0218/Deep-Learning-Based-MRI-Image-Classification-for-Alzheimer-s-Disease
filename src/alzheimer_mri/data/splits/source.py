"""Use the split labels supplied by the dataset layout."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from alzheimer_mri.common.errors import DataError
from alzheimer_mri.data.splits import register_split


class SourceSplit:
    name = "source"
    requires_source_split = True

    def assign(
        self,
        rows: Sequence[Mapping[str, Any]],
        *,
        ratios: Mapping[str, float],
        seed: int,
        split_names: Sequence[str],
    ) -> list[str]:
        allowed = set(split_names)
        assigned: list[str] = []
        for row in rows:
            source = str(row.get("source_split") or "")
            if source not in allowed:
                raise DataError(
                    f"样本 {row.get('path')} 的 source_split={source!r} "
                    f"不在配置的划分 {sorted(allowed)} 中"
                )
            assigned.append(source)
        return assigned


register_split(SourceSplit())
