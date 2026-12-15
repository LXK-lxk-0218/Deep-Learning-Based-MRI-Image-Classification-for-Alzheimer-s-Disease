"""Stable CSV readers and writers for snapshot tables."""

from __future__ import annotations

import csv
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

TABLE_FIELDS = ("path", "class_name", "label", "source_split", "split")
FILE_FIELDS = (
    "path",
    "sha256",
    "width",
    "height",
    "channels",
    "mode",
    "decode_ok",
    "decode_error",
    "pixel_sum",
    "pixel_sumsq",
    "pixel_count",
)


def write_table(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(TABLE_FIELDS), lineterminator="\n")
        writer.writeheader()
        for row in sorted(rows, key=lambda item: str(item["path"])):
            writer.writerow(
                {
                    "path": row["path"],
                    "class_name": row["class_name"],
                    "label": int(row["label"]),
                    "source_split": row.get("source_split") or "",
                    "split": row["split"],
                }
            )


def _json_field(value: Any) -> str:
    if value is None:
        return ""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def write_files(path: Path, files: Mapping[str, Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(FILE_FIELDS), lineterminator="\n")
        writer.writeheader()
        for rel in sorted(files):
            file = files[rel]
            writer.writerow(
                {
                    "path": rel,
                    "sha256": file.get("sha256") or "",
                    "width": file.get("width") if file.get("width") is not None else "",
                    "height": file.get("height") if file.get("height") is not None else "",
                    "channels": (file.get("channels") if file.get("channels") is not None else ""),
                    "mode": file.get("mode") or "",
                    "decode_ok": "true" if file.get("decode_ok") else "false",
                    "decode_error": file.get("decode_error") or "",
                    "pixel_sum": _json_field(file.get("pixel_sum")),
                    "pixel_sumsq": _json_field(file.get("pixel_sumsq")),
                    "pixel_count": int(file.get("pixel_count") or 0),
                }
            )


def read_table(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != TABLE_FIELDS:
            raise ValueError(f"table.csv 列不符合契约：{reader.fieldnames}")
        rows: list[dict[str, Any]] = []
        for raw in reader:
            rows.append(
                {
                    "path": raw["path"],
                    "class_name": raw["class_name"],
                    "label": int(raw["label"]),
                    "source_split": raw["source_split"],
                    "split": raw["split"],
                }
            )
        return rows


def _optional_int(value: str) -> int | None:
    return int(value) if value != "" else None


def _json_float_list(value: str) -> list[float] | None:
    return [float(item) for item in json.loads(value)] if value else None


def read_files(path: Path) -> dict[str, dict[str, Any]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != FILE_FIELDS:
            raise ValueError(f"files.csv 列不符合契约：{reader.fieldnames}")
        files: dict[str, dict[str, Any]] = {}
        for raw in reader:
            files[raw["path"]] = {
                "path": raw["path"],
                "sha256": raw["sha256"],
                "width": _optional_int(raw["width"]),
                "height": _optional_int(raw["height"]),
                "channels": _optional_int(raw["channels"]),
                "mode": raw["mode"],
                "decode_ok": raw["decode_ok"].lower() == "true",
                "decode_error": raw["decode_error"],
                "pixel_sum": _json_float_list(raw["pixel_sum"]),
                "pixel_sumsq": _json_float_list(raw["pixel_sumsq"]),
                "pixel_count": int(raw["pixel_count"]),
            }
        return files
