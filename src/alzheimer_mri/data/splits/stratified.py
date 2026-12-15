"""Class-stratified image-level split."""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from alzheimer_mri.data.splits import register_split
from alzheimer_mri.data.splits.base import allocate_counts


class StratifiedSplit:
    name = "stratified"
    requires_source_split = False

    def assign(
        self,
        rows: Sequence[Mapping[str, Any]],
        *,
        ratios: Mapping[str, float],
        seed: int,
        split_names: Sequence[str],
    ) -> list[str]:
        groups: dict[str, list[int]] = defaultdict(list)
        for index, row in enumerate(rows):
            groups[str(row["class_name"])].append(index)
        assigned = [""] * len(rows)
        for group_index, class_name in enumerate(sorted(groups)):
            indices = groups[class_name]
            # Derive an independent, deterministic shuffle per class.
            random.Random(seed + group_index).shuffle(indices)
            counts = allocate_counts(
                len(indices),
                split_names,
                ratios,
            )
            cursor = 0
            for name in split_names:
                for _ in range(counts[name]):
                    assigned[indices[cursor]] = name
                    cursor += 1
        return assigned


register_split(StratifiedSplit())
