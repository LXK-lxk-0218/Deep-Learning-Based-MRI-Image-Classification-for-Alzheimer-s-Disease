"""Training-split normalization statistics from the one-pass pixel moments."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from alzheimer_mri.common.errors import SnapshotError


def compute_train_stats(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    train_rows = [row for row in rows if row["split"] == "train" and int(row["label"]) >= 0]
    if not train_rows:
        raise SnapshotError("训练集为空，无法计算归一化统计量")
    channels = int(train_rows[0]["channels"])
    sums = [0.0] * channels
    sumsq = [0.0] * channels
    count = 0
    for row in train_rows:
        if not row["decode_ok"]:
            raise SnapshotError(f"训练集图像未通过解码：{row['path']}")
        if int(row["channels"]) != channels:
            raise SnapshotError("训练集图像通道数不一致")
        row_sums = [float(value) for value in row["pixel_sum"]]
        row_sumsq = [float(value) for value in row["pixel_sumsq"]]
        if len(row_sums) != channels or len(row_sumsq) != channels:
            raise SnapshotError(f"像素统计维数与通道数不一致：{row['path']}")
        for index in range(channels):
            sums[index] += row_sums[index]
            sumsq[index] += row_sumsq[index]
        count += int(row["pixel_count"])
    if count <= 0:
        raise SnapshotError("训练集像素数为 0")
    means = [value / count for value in sums]
    stds: list[float] = []
    for index in range(channels):
        variance = sumsq[index] / count - means[index] ** 2
        stds.append(max(math.sqrt(max(variance, 0.0)), 1e-6))
    return {
        "format_version": 1,
        "split": "train",
        "samples": len(train_rows),
        "channels": channels,
        "pixel_count": count,
        "mean": [round(value, 12) for value in means],
        "std": [round(value, 12) for value in stds],
        "method": "per-channel pixel mean/std from train split only",
    }
