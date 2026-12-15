"""The single definition of the dataset snapshot fingerprint."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from alzheimer_mri.common.fingerprint import canonical_json, sha256_text

FINGERPRINT_ALGORITHM = "sha256-canonical-table-v1"


def snapshot_fingerprint(
    rows: Sequence[Mapping[str, Any]],
    files: Mapping[str, Mapping[str, Any]],
) -> str:
    canonical_rows = []
    for row in sorted(rows, key=lambda item: str(item["path"])):
        path = str(row["path"])
        if path not in files:
            raise KeyError(f"缺少文件元数据：{path}")
        canonical_rows.append(
            {
                "path": path,
                "class_name": str(row["class_name"]),
                "label": int(row["label"]),
                "source_split": str(row.get("source_split") or ""),
                "split": str(row["split"]),
                "sha256": str(files[path]["sha256"]),
            }
        )
    return sha256_text(canonical_json(canonical_rows))
