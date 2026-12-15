from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from alzheimer_mri.data.checks import register_check
from alzheimer_mri.data.checks.base import Check, Finding


class KnownClassCheck(Check):
    name = "known_class"
    fields = ("path", "class_name", "label")
    defaults = {}

    def run(
        self,
        rows: Sequence[Mapping[str, Any]],
        params: Mapping[str, Any],
        context: Mapping[str, Any],
    ) -> list[Finding]:
        bad = [row for row in rows if int(row["label"]) < 0]
        if not bad:
            return []
        names = sorted({str(row["class_name"]) for row in bad})
        return [
            Finding(
                level="error",
                code="unknown_class",
                message=(
                    f"{len(bad)} 张图像的类别不在类别表中：{', '.join(names)}；"
                    "这些行的 label 保持为 -1"
                ),
                sample_paths=tuple(str(row["path"]) for row in bad),
            )
        ]


register_check(KnownClassCheck())
