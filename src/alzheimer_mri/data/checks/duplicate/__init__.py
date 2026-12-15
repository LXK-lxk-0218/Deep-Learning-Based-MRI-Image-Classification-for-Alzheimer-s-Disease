from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from alzheimer_mri.data.checks import register_check
from alzheimer_mri.data.checks.base import Check, Finding


class DuplicateCheck(Check):
    name = "duplicate"
    fields = ("path", "sha256", "label", "class_name")
    defaults = {}

    def run(
        self,
        rows: Sequence[Mapping[str, Any]],
        params: Mapping[str, Any],
        context: Mapping[str, Any],
    ) -> list[Finding]:
        groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
        for row in rows:
            if row["sha256"]:
                groups[str(row["sha256"])].append(row)
        findings: list[Finding] = []
        for digest in sorted(groups):
            group = groups[digest]
            if len(group) < 2:
                continue
            labels = sorted({int(row["label"]) for row in group})
            paths = tuple(str(row["path"]) for row in sorted(group, key=lambda r: r["path"]))
            if len(labels) > 1:
                findings.append(
                    Finding(
                        level="error",
                        code="duplicate_label_conflict",
                        message=(
                            f"内容重复但标签矛盾的文件组：{len(group)} 张，"
                            f"标签 {labels}，哈希 {digest[:12]}…"
                        ),
                        sample_paths=paths,
                    )
                )
            else:
                findings.append(
                    Finding(
                        level="warning",
                        code="duplicate_content",
                        message=(
                            f"发现 {len(group)} 张内容完全相同的图像，"
                            f"哈希 {digest[:12]}…；请确认是否需要剔除副本"
                        ),
                        sample_paths=paths,
                    )
                )
        return findings


register_check(DuplicateCheck())
