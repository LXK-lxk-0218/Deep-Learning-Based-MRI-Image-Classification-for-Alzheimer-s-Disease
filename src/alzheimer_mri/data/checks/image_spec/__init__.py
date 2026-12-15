from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from alzheimer_mri.data.checks import register_check
from alzheimer_mri.data.checks.base import Check, Finding


class ImageSpecCheck(Check):
    name = "image_spec"
    fields = ("path", "width", "height", "channels", "decode_ok")
    defaults = {}

    def run(
        self,
        rows: Sequence[Mapping[str, Any]],
        params: Mapping[str, Any],
        context: Mapping[str, Any],
    ) -> list[Finding]:
        expected = context.get("image")
        if not isinstance(expected, Mapping):
            return []
        width = int(expected["width"])
        height = int(expected["height"])
        channels = int(expected["channels"])
        bad = [
            row
            for row in rows
            if row["decode_ok"]
            and (
                int(row["width"]) != width
                or int(row["height"]) != height
                or int(row["channels"]) != channels
            )
        ]
        if not bad:
            return []
        first = bad[0]
        return [
            Finding(
                level="error",
                code="image_spec_mismatch",
                message=(
                    f"{len(bad)} 张图像不符合规格 "
                    f"{width}×{height}×{channels}（例如 {first['path']}："
                    f"{first['width']}×{first['height']}×{first['channels']}）"
                ),
                sample_paths=tuple(str(row["path"]) for row in bad),
            )
        ]


register_check(ImageSpecCheck())
