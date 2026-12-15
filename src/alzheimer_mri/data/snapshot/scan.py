"""One-pass reading of every discovered image."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from typing import Any

from alzheimer_mri.common.images import ImageDecodeError, decode_bytes, pixel_moments
from alzheimer_mri.data.layouts import DiscoveredSample


def scan_files(samples: Sequence[DiscoveredSample], root: Any) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for sample in samples:
        absolute = root / sample.path
        row: dict[str, Any] = {
            "path": sample.path,
            "class_name": sample.class_name,
            "label": sample.label,
            "source_split": sample.source_split,
            "sha256": "",
            "width": None,
            "height": None,
            "channels": None,
            "mode": "",
            "decode_ok": False,
            "decode_error": "",
            "pixel_sum": None,
            "pixel_sumsq": None,
            "pixel_count": 0,
        }
        try:
            data = absolute.read_bytes()
        except OSError as exc:
            row["decode_error"] = f"读取失败：{exc}"
            rows.append(row)
            continue
        row["sha256"] = hashlib.sha256(data).hexdigest()
        try:
            decoded = decode_bytes(data)
        except ImageDecodeError as exc:
            row["decode_error"] = str(exc)
            rows.append(row)
            continue
        sums, sumsq, count = pixel_moments(decoded)
        row.update(
            {
                "width": decoded.width,
                "height": decoded.height,
                "channels": decoded.channels,
                "mode": decoded.mode,
                "decode_ok": True,
                "pixel_sum": sums,
                "pixel_sumsq": sumsq,
                "pixel_count": count,
            }
        )
        rows.append(row)
    return rows
