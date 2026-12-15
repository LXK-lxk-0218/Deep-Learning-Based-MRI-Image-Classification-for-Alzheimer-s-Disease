"""Snapshot resolution, loading, and integrity verification."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from alzheimer_mri.common.errors import SnapshotError
from alzheimer_mri.common.paths import resolve_project_path
from alzheimer_mri.data.snapshot.csv_io import read_files, read_table
from alzheimer_mri.data.snapshot.fingerprint import (
    FINGERPRINT_ALGORITHM,
    snapshot_fingerprint,
)

_HEX_RE = re.compile(r"^[0-9a-f]{8,64}$")


@dataclass(frozen=True)
class Snapshot:
    path: Path
    manifest: dict[str, Any]
    rows: tuple[dict[str, Any], ...]
    files: dict[str, dict[str, Any]]
    root: Path

    @property
    def fingerprint(self) -> str:
        return str(self.manifest["fingerprint"])

    @property
    def dataset(self) -> str:
        return str(self.manifest["dataset"])


def _read_manifest(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise SnapshotError(f"快照清单不存在：{path}") from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise SnapshotError(f"快照清单无法读取：{path}：{exc}") from exc
    if not isinstance(data, dict):
        raise SnapshotError(f"快照清单不是对象：{path}")
    return data


def load_snapshot(
    snapshot_path: Path,
    project_root: Path,
    *,
    verify_data: bool = False,
    expected_fingerprint: str | None = None,
) -> Snapshot:
    snapshot_path = Path(snapshot_path)
    if snapshot_path.is_file():
        snapshot_dir = snapshot_path.parent
    else:
        snapshot_dir = snapshot_path
    manifest = _read_manifest(snapshot_dir / "manifest.json")
    if int(manifest.get("format_version", 0)) != 1:
        raise SnapshotError(f"不支持的快照格式版本：{manifest.get('format_version')}")
    if manifest.get("fingerprint_algorithm") != FINGERPRINT_ALGORITHM:
        raise SnapshotError(f"不支持的快照指纹算法：{manifest.get('fingerprint_algorithm')}")
    rows = read_table(snapshot_dir / "table.csv")
    files = read_files(snapshot_dir / "files.csv")
    table_paths = {row["path"] for row in rows}
    if table_paths != set(files):
        raise SnapshotError("快照 table.csv 与 files.csv 的文件集合不一致")
    recomputed = snapshot_fingerprint(rows, files)
    if recomputed != manifest.get("fingerprint"):
        raise SnapshotError("快照内容与 manifest 中记录的指纹不一致")
    if expected_fingerprint is not None and recomputed != expected_fingerprint:
        raise SnapshotError(f"快照指纹不匹配：期望 {expected_fingerprint}，实际 {recomputed}")
    root = resolve_project_path(project_root, str(manifest["root"]))
    snapshot = Snapshot(
        path=snapshot_dir,
        manifest=manifest,
        rows=tuple(rows),
        files=files,
        root=root,
    )
    if verify_data:
        verify_snapshot(snapshot)
    return snapshot


def verify_snapshot(snapshot: Snapshot) -> None:
    for row in snapshot.rows:
        path = str(row["path"])
        expected = snapshot.files[path]["sha256"]
        absolute = snapshot.root / path
        try:
            data = absolute.read_bytes()
        except OSError as exc:
            raise SnapshotError(f"快照数据文件不可读：{path}：{exc}") from exc
        actual = hashlib.sha256(data).hexdigest()
        if actual != expected:
            raise SnapshotError(
                f"快照数据文件内容已改变：{path}（期望 {expected[:12]}…，实际 {actual[:12]}…）"
            )


def resolve_snapshot(
    project_root: Path,
    *,
    dataset: str,
    processed_root: Path,
    snapshot: str | Path | None = None,
    fingerprint: str | None = None,
) -> Path:
    processed_root = Path(processed_root)
    if snapshot is not None:
        candidate = Path(snapshot)
        if not candidate.is_absolute():
            candidate = resolve_project_path(project_root, candidate)
        if candidate.is_file():
            candidate = candidate.parent
        if not (candidate / "manifest.json").is_file():
            raise SnapshotError(f"不是有效的快照目录：{candidate}")
    elif fingerprint is not None:
        candidate = processed_root / "snapshots" / fingerprint[:16]
        if not (candidate / "manifest.json").is_file():
            candidate = _find_snapshot_by_fingerprint(processed_root, fingerprint)
    else:
        latest_path = processed_root / "latest.json"
        if not latest_path.is_file():
            raise SnapshotError(f"找不到最新快照：{latest_path}；请先运行 prepare")
        try:
            latest = json.loads(latest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise SnapshotError(f"latest.json 无法读取：{exc}") from exc
        candidate = processed_root / str(latest["snapshot"])
    manifest = _read_manifest(candidate / "manifest.json")
    if manifest.get("dataset") != dataset:
        raise SnapshotError(f"快照属于数据集 {manifest.get('dataset')!r}，不是 {dataset!r}")
    if fingerprint is not None and manifest.get("fingerprint") != fingerprint:
        raise SnapshotError(
            f"快照指纹不匹配：期望 {fingerprint}，实际 {manifest.get('fingerprint')}"
        )
    return candidate


def _find_snapshot_by_fingerprint(processed_root: Path, fingerprint: str) -> Path:
    snapshots_root = processed_root / "snapshots"
    if snapshots_root.is_dir():
        for manifest_path in sorted(snapshots_root.glob("*/manifest.json")):
            manifest = _read_manifest(manifest_path)
            if manifest.get("fingerprint") == fingerprint:
                return manifest_path.parent
    raise SnapshotError(f"找不到指纹为 {fingerprint} 的快照")


def resolve_snapshot_argument(
    project_root: Path,
    *,
    dataset: str,
    processed_root: Path,
    value: str | Path | None,
) -> Path:
    """Resolve None=latest, a hex fingerprint, or a snapshot path."""

    if value is None:
        return resolve_snapshot(project_root, dataset=dataset, processed_root=processed_root)
    text = str(value)
    candidate = Path(value)
    if not candidate.is_absolute():
        candidate = resolve_project_path(project_root, candidate)
    if candidate.exists():
        return resolve_snapshot(
            project_root,
            dataset=dataset,
            processed_root=processed_root,
            snapshot=candidate,
        )
    if _HEX_RE.match(text.lower()):
        return resolve_snapshot(
            project_root,
            dataset=dataset,
            processed_root=processed_root,
            fingerprint=text.lower(),
        )
    return resolve_snapshot(
        project_root,
        dataset=dataset,
        processed_root=processed_root,
        snapshot=text,
    )
