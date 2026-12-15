from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from alzheimer_mri.data.checks import register_check
from alzheimer_mri.data.checks.base import Check, Finding


class ReadableCheck(Check):
    name = "readable"
    fields = ("path", "decode_ok", "decode_error")
    defaults = {}

    def run(
        self,
        rows: Sequence[Mapping[str, Any]],
        params: Mapping[str, Any],
        context: Mapping[str, Any],
    ) -> list[Finding]:
        bad = [row for row in rows if not row["decode_ok"]]
        if not bad:
            return []
        first = bad[0]
        message = (
            f"{len(bad)} 张图像无法解码，例如 {first['path']}："
            f"{first['decode_error'] or '未知错误'}"
        )
        return [
            Finding(
                level="error",
                code="image_unreadable",
                message=message,
                sample_paths=tuple(str(row["path"]) for row in bad),
            )
        ]


register_check(ReadableCheck())
