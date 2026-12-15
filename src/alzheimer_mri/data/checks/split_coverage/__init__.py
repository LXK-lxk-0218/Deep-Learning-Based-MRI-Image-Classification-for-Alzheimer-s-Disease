from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from alzheimer_mri.data.checks import register_check
from alzheimer_mri.data.checks.base import Check, Finding


class SplitCoverageCheck(Check):
    name = "split_coverage"
    fields = ("path", "class_name", "label", "split")
    defaults = {}

    def run(
        self,
        rows: Sequence[Mapping[str, Any]],
        params: Mapping[str, Any],
        context: Mapping[str, Any],
    ) -> list[Finding]:
        splits = [str(name) for name in context.get("split_names", [])]
        classes = [str(name) for name in context.get("class_names", [])]
        counts = Counter(
            (str(row["split"]), str(row["class_name"])) for row in rows if int(row["label"]) >= 0
        )
        missing = [
            (split_name, class_name)
            for split_name in splits
            for class_name in classes
            if counts[(split_name, class_name)] == 0
        ]
        unexpected = sorted({str(row["split"]) for row in rows} - set(splits))
        findings: list[Finding] = []
        if missing:
            findings.append(
                Finding(
                    level="error",
                    code="missing_class_in_split",
                    message="以下划分缺少类别："
                    + "；".join(f"{split_name}/{class_name}" for split_name, class_name in missing),
                )
            )
        if unexpected:
            findings.append(
                Finding(
                    level="error",
                    code="unexpected_split",
                    message=f"出现配置之外的 split：{', '.join(unexpected)}",
                    sample_paths=tuple(
                        str(row["path"]) for row in rows if str(row["split"]) in unexpected
                    ),
                )
            )
        return findings


register_check(SplitCoverageCheck())
