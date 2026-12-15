"""Evaluate a model package against a verified snapshot and publish reports."""

from __future__ import annotations

import csv
import json
import logging
import math
import shutil
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from alzheimer_mri.common.errors import CommandError
from alzheimer_mri.common.paths import utc_now_iso
from alzheimer_mri.common.timing import Timer
from alzheimer_mri.data.config import dataset_config_path, load_dataset_config
from alzheimer_mri.data.snapshot.io import (
    load_snapshot,
    resolve_snapshot_argument,
)
from alzheimer_mri.evaluate.reports import render_evaluation_markdown
from alzheimer_mri.metrics import compute_classification_metrics
from alzheimer_mri.model_io.images import load_and_preprocess
from alzheimer_mri.model_io.package import load_model_package, parameter_count

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EvaluationResult:
    metrics: dict[str, Any]
    published_dir: Path
    report_path: Path
    run_dir: Path
    num_images: int


def _chunks(rows: list[dict[str, Any]], batch_size: int) -> list[list[dict[str, Any]]]:
    return [rows[index : index + batch_size] for index in range(0, len(rows), batch_size)]


def _predict_rows(
    package: Any,
    rows: list[dict[str, Any]],
    root: Path,
    device: str,
    batch_size: int,
) -> tuple[list[int], list[list[float]]]:
    predictions: list[int] = []
    probabilities: list[list[float]] = []
    with torch.inference_mode():
        for batch_rows in _chunks(rows, batch_size):
            tensors = [
                load_and_preprocess(
                    root / str(row["path"]),
                    package.plan,
                    display_path=str(row["path"]),
                )
                for row in batch_rows
            ]
            batch = torch.stack(tensors).to(device)
            logits = package.model(batch)
            probs = torch.softmax(logits, dim=1).cpu()
            for row_probs in probs:
                values = [float(value) for value in row_probs.tolist()]
                probabilities.append(values)
                predictions.append(max(range(len(values)), key=values.__getitem__))
    return predictions, probabilities


def _write_predictions(
    path: Path,
    rows: list[dict[str, Any]],
    predictions: list[int],
    probabilities: list[list[float]],
    class_names: list[str],
) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "path",
                "true_label",
                "true_class",
                "predicted_label",
                "predicted_class",
                "confidence",
                "probabilities",
            ],
            lineterminator="\n",
        )
        writer.writeheader()
        for row, predicted, probs in zip(rows, predictions, probabilities, strict=True):
            label = int(row["label"])
            writer.writerow(
                {
                    "path": row["path"],
                    "true_label": label,
                    "true_class": row["class_name"],
                    "predicted_label": predicted,
                    "predicted_class": class_names[predicted],
                    "confidence": f"{probs[predicted]:.8f}",
                    "probabilities": json.dumps(probs, ensure_ascii=False),
                }
            )


def _synchronize(device: str) -> None:
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()


def _measure_forward_latency(
    package: Any,
    device: str,
    *,
    warmup: int = 5,
    repeats: int = 30,
) -> dict[str, Any]:
    sample = torch.zeros(
        1,
        package.plan.model_channels,
        package.plan.model_height,
        package.plan.model_width,
        device=device,
    )
    with torch.inference_mode():
        for _ in range(warmup):
            package.model(sample)
            _synchronize(device)
        timings: list[float] = []
        for _ in range(repeats):
            timer = Timer("single-image-forward")
            with timer:
                package.model(sample)
                _synchronize(device)
            timings.append(timer.elapsed_seconds * 1000.0)
    return {
        "device": device,
        "batch_size": 1,
        "warmup": warmup,
        "repeats": repeats,
        "forward_ms_mean": round(statistics.mean(timings), 6),
        "forward_ms_median": round(statistics.median(timings), 6),
        "forward_ms_p95": round(sorted(timings)[math.ceil(0.95 * len(timings)) - 1], 6),
    }


def evaluate_model(
    *,
    package_path: Path,
    project_root: Path,
    run_dir: Path,
    split: str = "test",
    device: str = "auto",
    batch_size: int = 32,
    snapshot: str | None = None,
) -> EvaluationResult:
    actual_device = "cuda" if device == "auto" and torch.cuda.is_available() else device
    if actual_device == "auto":
        actual_device = "cpu"
    if actual_device == "cuda" and not torch.cuda.is_available():
        raise CommandError("评估要求 cuda，但没有可用 GPU")
    package = load_model_package(package_path, device=actual_device)
    dataset_config = load_dataset_config(
        dataset_config_path(project_root, package.dataset), project_root
    )
    expected_classes = {item.label: item.name for item in dataset_config.classes}
    package_classes = {int(item["label"]): str(item["name"]) for item in package.classes}
    if expected_classes != package_classes:
        raise CommandError("模型包类别表与当前数据集配置不一致")
    if (
        package.plan.source_channels != dataset_config.image.channels
        or package.plan.source_height != dataset_config.image.height
        or package.plan.source_width != dataset_config.image.width
    ):
        raise CommandError("模型包预处理方案与当前数据集图像规格不一致")
    snapshot_path = resolve_snapshot_argument(
        project_root,
        dataset=dataset_config.name,
        processed_root=dataset_config.processed_root,
        value=snapshot,
    )
    snapshot = load_snapshot(
        snapshot_path,
        project_root,
        verify_data=True,
        expected_fingerprint=package.snapshot_fingerprint,
    )
    rows = [row for row in snapshot.rows if row["split"] == split]
    if not rows:
        raise CommandError(f"快照中没有划分 {split!r} 的样本")
    rows.sort(key=lambda row: row["path"])
    class_names = [str(item["name"]) for item in package.classes]
    inference_timer = Timer("test-inference")
    with inference_timer:
        predictions, probabilities = _predict_rows(
            package, rows, snapshot.root, actual_device, batch_size
        )
    y_true = [int(row["label"]) for row in rows]
    metrics = compute_classification_metrics(y_true, predictions, class_names)

    training_summary = dict(package.payload.get("training_summary") or {})
    training_config_fingerprint = str(package.payload.get("config_fingerprint") or "")
    payload: dict[str, Any] = {
        "format_version": 1,
        "dataset": dataset_config.name,
        "split": split,
        "snapshot_fingerprint": package.snapshot_fingerprint,
        "training_config_fingerprint": training_config_fingerprint,
        "model": {
            "name": package.model_name,
            "parameter_count": parameter_count(package.model),
            "package_size_bytes": package.path.stat().st_size,
            "training_summary": training_summary,
        },
        "data": {
            "num_images": len(rows),
            "class_names": class_names,
        },
        "metrics": metrics,
        "evaluation_policy": "test is used only for this final evaluation; val selects models",
    }
    metrics_path = run_dir / "metrics.json"
    metrics_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    report_path = run_dir / "report.md"
    report_path.write_text(render_evaluation_markdown(payload), encoding="utf-8")
    _write_predictions(
        run_dir / "predictions.csv",
        rows,
        predictions,
        probabilities,
        class_names,
    )
    cost = _measure_forward_latency(package, actual_device)
    cost.update(
        {
            "format_version": 1,
            "model": package.model_name,
            "snapshot_fingerprint": package.snapshot_fingerprint,
            "test_inference_seconds": round(inference_timer.elapsed_seconds, 6),
            "measured_at": utc_now_iso(),
        }
    )
    (run_dir / "cost.json").write_text(
        json.dumps(cost, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    published_dir = project_root / "reports" / dataset_config.name / package.model_name
    published_dir.mkdir(parents=True, exist_ok=True)
    for filename in ("metrics.json", "report.md", "predictions.csv", "cost.json"):
        shutil.copy2(run_dir / filename, published_dir / filename)
    logger.info(
        "评估完成：%s，accuracy=%.6f，macro_f1=%.6f（%d 张）",
        package.model_name,
        metrics["accuracy"],
        metrics["macro_f1"],
        len(rows),
    )
    return EvaluationResult(
        metrics=payload,
        published_dir=published_dir,
        report_path=published_dir / "report.md",
        run_dir=run_dir,
        num_images=len(rows),
    )
