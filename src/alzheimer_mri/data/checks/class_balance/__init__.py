from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from alzheimer_mri.data.checks import register_check
from alzheimer_mri.data.checks.base import Check, Finding


class ClassBalanceCheck(Check):
    name = "class_balance"
    fields = ("path", "class_name", "label", "split")
    defaults = {"max_imbalance_ratio": 5.0, "min_per_class": 1}

    def run(
        self,
        rows: Sequence[Mapping[str, Any]],
        params: Mapping[str, Any],
        context: Mapping[str, Any],
    ) -> list[Finding]:
        train_rows = [row for row in rows if row["split"] == "train" and int(row["label"]) >= 0]
        if not train_rows:
            return []
        counts = Counter(str(row["class_name"]) for row in train_rows)
        class_names = [str(name) for name in context.get("class_names", [])]
        names = class_names or sorted(counts)
        for name in names:
            counts.setdefault(name, 0)
        counts_only = [counts[name] for name in names]
        minimum = min(counts_only)
        maximum = max(counts_only)
        ratio = float("inf") if minimum == 0 else maximum / minimum
        min_required = int(params["min_per_class"])
        max_ratio = float(params["max_imbalance_ratio"])
        findings: list[Finding] = []
        flagged = [name for name in names if counts[name] < min_required]
        if flagged:
            findings.append(
                Finding(
                    level="warning",
                    code="class_below_minimum",
                    message="训练集类别数量低于下限："
                    + "，".join(f"{name}={counts[name]}" for name in flagged),
                    sample_paths=tuple(
                        str(row["path"]) for row in train_rows if str(row["class_name"]) in flagged
                    ),
                )
            )
        if minimum > 0 and ratio > max_ratio:
            least = [name for name in names if counts[name] == minimum]
            findings.append(
                Finding(
                    level="warning",
                    code="class_imbalance",
                    message=(
                        f"训练集最大/最小类别比为 {ratio:.2f}，超过阈值 {max_ratio:.2f}；"
                        f"最少类别：{', '.join(f'{name}={minimum}' for name in least)}"
                    ),
                    sample_paths=tuple(
                        str(row["path"]) for row in train_rows if str(row["class_name"]) in least
                    ),
                )
            )
        return findings


register_check(ClassBalanceCheck())
