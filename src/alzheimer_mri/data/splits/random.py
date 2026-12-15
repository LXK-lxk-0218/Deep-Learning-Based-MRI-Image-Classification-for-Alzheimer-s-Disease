"""Random image-level split."""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from typing import Any

from alzheimer_mri.data.splits import register_split
from alzheimer_mri.data.splits.base import allocate_counts


class RandomSplit:
    name = "random"
    requires_source_split = False

    def assign(
        self,
        rows: Sequence[Mapping[str, Any]],
        *,
        ratios: Mapping[str, float],
        seed: int,
        split_names: Sequence[str],
    ) -> list[str]:
        order = list(range(len(rows)))
        random.Random(seed).shuffle(order)
        counts = allocate_counts(len(rows), split_names, ratios)
        assigned = [""] * len(rows)
        cursor = 0
        for name in split_names:
            for _ in range(counts[name]):
                assigned[order[cursor]] = name
                cursor += 1
        return assigned


register_split(RandomSplit())
