"""Scan once, check twice around explicit exclusions, then publish a snapshot."""

from __future__ import annotations

import csv
import json
import logging
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

from alzheimer_mri.common.errors import DataError, DataValidationError
from alzheimer_mri.common.paths import utc_now_iso, utc_stamp
from alzheimer_mri.common.timing import Timer
from alzheimer_mri.common.yaml_io import write_yaml_file
from alzheimer_mri.data.checks import render_checks_markdown, run_checks
from alzheimer_mri.data.config import (
    DatasetConfig,
    ExcludeEntry,
    load_exclude_list,
)
from alzheimer_mri.data.layouts import LAYOUTS, LayoutRequest
from alzheimer_mri.data.snapshot import (
    FINGERPRINT_ALGORITHM,
    scan_files,
    snapshot_fingerprint,
    write_files,
    write_table,
)
from alzheimer_mri.data.splits import SPLITS
from alzheimer_mri.data.stats import compute_train_stats

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PrepareResult:
    snapshot_path: Path
    fingerprint: str
    total: int
    split_counts: dict[str, int]
    class_counts: dict[str, int]
    excluded: int
    warnings: int


def _file_record(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "path": row["path"],
        "sha256": row["sha256"],
        "width": row["width"],
        "height": row["height"],
        "channels": row["channels"],
        "mode": row["mode"],
        "decode_ok": row["decode_ok"],
        "decode_error": row["decode_error"],
        "pixel_sum": row["pixel_sum"],
        "pixel_sumsq": row["pixel_sumsq"],
        "pixel_count": row["pixel_count"],
    }


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _write_checks(directory: Path, report: dict[str, Any], dataset: str) -> None:
    _write_json(directory / "checks.json", report)
    (directory / "checks.md").write_text(
        render_checks_markdown(report, dataset=dataset),
        encoding="utf-8",
    )


def _check_context(config: DatasetConfig) -> dict[str, Any]:
    return {
        "class_names": list(config.class_names),
        "split_names": list(config.split.ratios),
        "image": {
            "height": config.image.height,
            "width": config.image.width,
            "channels": config.image.channels,
        },
    }


def _run_checks(
    config: DatasetConfig,
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    return run_checks(rows, config.checks, _check_context(config))


def _exclude_rows(
    rows: list[dict[str, Any]],
    entries: tuple[ExcludeEntry, ...],
) -> tuple[list[dict[str, Any]], dict[str, ExcludeEntry]]:
    available = {row["path"] for row in rows}
    missing = [entry.path for entry in entries if entry.path not in available]
    if missing:
        raise DataError("剔除清单包含扫描结果中不存在的路径：" + ", ".join(missing[:5]))
    mapping = {entry.path: entry for entry in entries}
    filtered = [row for row in rows if row["path"] not in mapping]
    return filtered, mapping


def _write_excluded(
    path: Path,
    entries: tuple[ExcludeEntry, ...],
    scanned_rows: list[dict[str, Any]],
) -> None:
    sha_by_path = {row["path"]: row["sha256"] for row in scanned_rows}
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["path", "reason", "sha256"],
            lineterminator="\n",
        )
        writer.writeheader()
        for entry in sorted(entries, key=lambda item: item.path):
            writer.writerow(
                {
                    "path": entry.path,
                    "reason": entry.reason,
                    "sha256": sha_by_path.get(entry.path, ""),
                }
            )


def _counts(rows: list[dict[str, Any]], config: DatasetConfig) -> dict[str, Any]:
    return {
        "total": len(rows),
        "splits": {
            name: sum(1 for row in rows if row["split"] == name) for name in config.split.ratios
        },
        "classes": {
            name: sum(1 for row in rows if int(row["label"]) == label)
            for label, name in enumerate(config.class_names)
        },
        "split_classes": {
            split_name: {
                class_name: sum(
                    1
                    for row in rows
                    if row["split"] == split_name and row["class_name"] == class_name
                )
                for class_name in config.class_names
            }
            for split_name in config.split.ratios
        },
    }


def _blocked_dir(processed_root: Path, run_id: str) -> Path:
    candidate = processed_root / "blocked" / f"{utc_stamp()}-{run_id}"
    index = 2
    while candidate.exists():
        candidate = processed_root / "blocked" / f"{utc_stamp()}-{run_id}-{index}"
        index += 1
    candidate.mkdir(parents=True)
    return candidate


def prepare_dataset(
    config: DatasetConfig,
    project_root: Path,
    *,
    run_id: str,
) -> PrepareResult:
    timer = Timer("prepare")
    with timer:
        entries = load_exclude_list(config.exclude_path, label=config.exclude_display)
        layout = LAYOUTS.get(config.layout.kind)
        request = LayoutRequest(
            extensions=frozenset(config.image.extensions),
            class_labels=config.class_labels,
            split_dirs=config.layout.split_dirs,
            filename_prefixes=config.layout.filename_prefixes,
        )
        discovered = layout.discover(config.root, request)
        if not discovered:
            raise DataError(f"在 {config.root} 下没有发现图像；请检查 layout 与扩展名配置")
        scan_timer = Timer("scan")
        with scan_timer:
            scanned_rows = scan_files(discovered, config.root)
        logger.info(
            "只读扫描：%d 个文件，耗时 %.3f 秒", len(scanned_rows), scan_timer.elapsed_seconds
        )

        split_names = tuple(config.split.ratios)
        strategy = SPLITS.get(config.split.method)
        assigned = strategy.assign(
            scanned_rows,
            ratios=config.split.ratios,
            seed=config.split.seed,
            split_names=split_names,
        )
        for row, split_name in zip(scanned_rows, assigned, strict=True):
            row["split"] = split_name

        pre_report = _run_checks(config, scanned_rows)
        filtered_rows, excluded_map = _exclude_rows(scanned_rows, entries)
        final_report = _run_checks(config, filtered_rows)

        if int(final_report["summary"]["errors"]) > 0:
            blocked = _blocked_dir(config.processed_root, run_id)
            write_table(blocked / "table.csv", filtered_rows)
            write_files(
                blocked / "files.csv",
                {row["path"]: _file_record(row) for row in filtered_rows},
            )
            write_table(blocked / "table_scanned.csv", scanned_rows)
            _write_json(blocked / "checks.json", final_report)
            _write_json(blocked / "checks_pre_exclusion.json", pre_report)
            (blocked / "checks.md").write_text(
                render_checks_markdown(final_report, dataset=config.name),
                encoding="utf-8",
            )
            _write_excluded(blocked / "excluded.csv", entries, scanned_rows)
            write_yaml_file(blocked / "effective_config.yaml", config.raw)
            raise DataValidationError(
                f"数据检查发现 {final_report['summary']['errors']} 条未解决的 error；"
                f"审计产物已写入 {blocked}；未更新 latest 快照"
            )

        files = {row["path"]: _file_record(row) for row in filtered_rows}
        fingerprint = snapshot_fingerprint(filtered_rows, files)
        stats = compute_train_stats(filtered_rows)
        counts = _counts(filtered_rows, config)
        excluded = len(excluded_map)
        if final_report["summary"]["warnings"]:
            logger.warning("数据检查有 %d 条 warning", final_report["summary"]["warnings"])

        snapshot_id = fingerprint[:16]
        snapshots_root = config.processed_root / "snapshots"
        snapshots_root.mkdir(parents=True, exist_ok=True)
        final_dir = snapshots_root / snapshot_id
        temp_dir = snapshots_root / f".tmp-{uuid4().hex}"
        temp_dir.mkdir(parents=True)
        try:
            write_table(temp_dir / "table.csv", filtered_rows)
            write_files(temp_dir / "files.csv", files)
            _write_json(temp_dir / "stats.json", stats)
            _write_json(temp_dir / "checks.json", final_report)
            _write_json(temp_dir / "checks_pre_exclusion.json", pre_report)
            (temp_dir / "checks.md").write_text(
                render_checks_markdown(final_report, dataset=config.name),
                encoding="utf-8",
            )
            _write_excluded(temp_dir / "excluded.csv", entries, scanned_rows)
            write_yaml_file(temp_dir / "effective_config.yaml", config.raw)
            manifest: dict[str, Any] = {
                "format_version": 1,
                "dataset": config.name,
                "fingerprint": fingerprint,
                "fingerprint_algorithm": FINGERPRINT_ALGORITHM,
                "table_file": "table.csv",
                "files_file": "files.csv",
                "stats_file": "stats.json",
                "checks_file": "checks.json",
                "checks_pre_exclusion_file": "checks_pre_exclusion.json",
                "root": config.raw_root,
                "config_file": config.config_display,
                "config_fingerprint": config.fingerprint,
                "exclude_file": config.exclude_display,
                "excluded": excluded,
                "created_at": utc_now_iso(),
                "counts": counts,
                "stats": stats,
                "classes": [{"name": item.name, "label": item.label} for item in config.classes],
                "image": {
                    "extensions": list(config.image.extensions),
                    "channels": config.image.channels,
                    "height": config.image.height,
                    "width": config.image.width,
                },
                "layout": {
                    "type": config.layout.kind,
                    "split_dirs": config.layout.split_dirs,
                    "filename_prefixes": config.layout.filename_prefixes,
                },
                "split": {
                    "method": config.split.method,
                    "seed": config.split.seed,
                    "ratios": config.split.ratios,
                },
                "provenance": config.provenance,
                "checks_summary": final_report["summary"],
            }
            _write_json(temp_dir / "manifest.json", manifest)
            if final_dir.exists():
                shutil.rmtree(final_dir)
            temp_dir.rename(final_dir)
        except Exception:
            if temp_dir.exists():
                shutil.rmtree(temp_dir, ignore_errors=True)
            raise

        latest = {
            "format_version": 1,
            "dataset": config.name,
            "fingerprint": fingerprint,
            "snapshot": f"snapshots/{snapshot_id}",
            "updated_at": utc_now_iso(),
        }
        _write_json(config.processed_root / "latest.json", latest)
        logger.info("快照已发布：%s（%d 张，%s）", final_dir, len(filtered_rows), fingerprint)

    return PrepareResult(
        snapshot_path=final_dir,
        fingerprint=fingerprint,
        total=len(filtered_rows),
        split_counts=dict(counts["splits"]),
        class_counts=dict(counts["classes"]),
        excluded=excluded,
        warnings=int(final_report["summary"]["warnings"]),
    )
