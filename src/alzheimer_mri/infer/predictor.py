"""Prediction engine. It never imports the training package."""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from alzheimer_mri.common.errors import CommandError, InputValidationError
from alzheimer_mri.common.paths import resolve_project_path
from alzheimer_mri.common.timing import Timer
from alzheimer_mri.data.config import dataset_config_path, load_dataset_config
from alzheimer_mri.data.snapshot.io import load_snapshot, resolve_snapshot
from alzheimer_mri.model_io.images import load_and_preprocess
from alzheimer_mri.model_io.package import ModelPackage

logger = logging.getLogger(__name__)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
_HEX_RE = re.compile(r"^[0-9a-f]{8,64}$")


@dataclass(frozen=True)
class PredictionResult:
    output_path: Path
    total: int
    valid: int
    errors: int
    source: Path


def _source_files(source: Path) -> tuple[list[Path], Path]:
    if source.is_file():
        return [source], source.parent
    if not source.is_dir():
        raise CommandError(f"输入不存在：{source}")
    files = sorted(
        path
        for path in source.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not files:
        raise CommandError(f"输入目录为空或不含支持的图像：{source}")
    return files, source


def _display(path: Path, base: Path, is_single: bool) -> str:
    return path.name if is_single else path.relative_to(base).as_posix()


def _file_sha256(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def _snapshot_labels(
    package: ModelPackage,
    *,
    project_root: Path,
    snapshot: str | None,
) -> dict[str, tuple[int, str]] | None:
    try:
        dataset_config = load_dataset_config(
            dataset_config_path(project_root, package.dataset),
            project_root,
        )
    except Exception:
        if snapshot is not None:
            raise
        return None
    try:
        if snapshot is None:
            snapshot_path = resolve_snapshot(
                project_root,
                dataset=package.dataset,
                processed_root=dataset_config.processed_root,
                fingerprint=package.snapshot_fingerprint,
            )
        else:
            candidate = Path(snapshot)
            if candidate.exists():
                snapshot_path = resolve_snapshot(
                    project_root,
                    dataset=package.dataset,
                    processed_root=dataset_config.processed_root,
                    snapshot=candidate,
                )
            elif _HEX_RE.match(snapshot):
                snapshot_path = resolve_snapshot(
                    project_root,
                    dataset=package.dataset,
                    processed_root=dataset_config.processed_root,
                    fingerprint=snapshot,
                )
            else:
                snapshot_path = resolve_snapshot(
                    project_root,
                    dataset=package.dataset,
                    processed_root=dataset_config.processed_root,
                    snapshot=resolve_project_path(project_root, snapshot),
                )
        loaded = load_snapshot(
            snapshot_path,
            project_root,
            verify_data=False,
            expected_fingerprint=package.snapshot_fingerprint,
        )
    except Exception:
        if snapshot is not None:
            raise
        logger.warning("找不到与模型包匹配的快照，预测不会附带真实类别")
        return None
    by_sha256: dict[str, tuple[int, str]] = {}
    for row in loaded.rows:
        file = loaded.files[str(row["path"])]
        by_sha256[str(file["sha256"])] = (int(row["label"]), str(row["class_name"]))
    return by_sha256


def predict(
    package: ModelPackage,
    *,
    source: Path,
    output_path: Path,
    project_root: Path,
    snapshot: str | None = None,
    batch_size: int = 32,
) -> PredictionResult:
    """Predict a single file or a folder; every bad input gets an error row."""

    files, base = _source_files(source)
    is_single = source.is_file()
    label_lookup = _snapshot_labels(package, project_root=project_root, snapshot=snapshot)
    labels = [str(item["name"]) for item in package.classes]
    valid_items: list[dict[str, Any]] = []
    error_rows: list[dict[str, str]] = []
    total_timer = Timer("prediction")
    with total_timer:
        for path in files:
            display = _display(path, base, is_single)
            try:
                tensor = load_and_preprocess(
                    path,
                    package.plan,
                    display_path=display,
                )
            except (InputValidationError, OSError) as exc:
                error_rows.append(
                    {
                        "path": display,
                        "status": "error",
                        "predicted_class": "",
                        "probability": "",
                        "true_class": "",
                        "error": str(exc),
                    }
                )
                continue
            sha = _file_sha256(path)
            true_class = ""
            if label_lookup is not None and sha is not None and sha in label_lookup:
                true_class = label_lookup[sha][1]
            valid_items.append(
                {
                    "display": display,
                    "tensor": tensor,
                    "true_class": true_class,
                }
            )

        predictions: list[tuple[str, int, float]] = []
        with torch.inference_mode():
            for start in range(0, len(valid_items), batch_size):
                chunk = valid_items[start : start + batch_size]
                batch = torch.stack([item["tensor"] for item in chunk]).to(package.device)
                logits = package.model(batch)
                probs = torch.softmax(logits, dim=1).cpu()
                for item, row_probs in zip(chunk, probs, strict=True):
                    values = [float(value) for value in row_probs.tolist()]
                    predicted = max(range(len(values)), key=values.__getitem__)
                    predictions.append((str(item["display"]), predicted, values[predicted]))
    prediction_map = {
        path: (predicted, probability) for path, predicted, probability in predictions
    }

    valid_rows: list[dict[str, str]] = []
    for item in valid_items:
        predicted, probability = prediction_map[str(item["display"])]
        valid_rows.append(
            {
                "path": str(item["display"]),
                "status": "ok",
                "predicted_class": labels[predicted],
                "probability": f"{probability:.8f}",
                "true_class": str(item["true_class"]),
                "error": "",
            }
        )
    all_rows = sorted(valid_rows + error_rows, key=lambda row: row["path"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "path",
                "status",
                "predicted_class",
                "probability",
                "true_class",
                "error",
            ],
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(all_rows)
    summary = {
        "format_version": 1,
        "source": str(source),
        "total": len(all_rows),
        "valid": len(valid_rows),
        "errors": len(error_rows),
        "elapsed_seconds": round(total_timer.elapsed_seconds, 6),
    }
    (output_path.parent / "prediction_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return PredictionResult(
        output_path=output_path,
        total=len(all_rows),
        valid=len(valid_rows),
        errors=len(error_rows),
        source=source,
    )
