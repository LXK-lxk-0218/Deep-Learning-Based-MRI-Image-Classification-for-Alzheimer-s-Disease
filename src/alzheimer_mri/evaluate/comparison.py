"""Multi-model comparison with strict dataset/snapshot compatibility checks."""

from __future__ import annotations

import json
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from alzheimer_mri.common.errors import CommandError
from alzheimer_mri.data.config import dataset_config_path, load_dataset_config
from alzheimer_mri.data.snapshot.io import load_snapshot, resolve_snapshot
from alzheimer_mri.metrics import compute_classification_metrics


@dataclass(frozen=True)
class ComparisonResult:
    markdown_path: Path
    json_path: Path
    best_model: str
    best_macro_f1: float


def _read_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CommandError(f"无法读取 {path}：{exc}") from exc
    if not isinstance(data, dict):
        raise CommandError(f"{path} 不是 JSON 对象")
    return data


def _baselines(rows: list[dict[str, Any]], class_names: list[str]) -> dict[str, Any]:
    labels = [int(row["label"]) for row in rows]
    counts = Counter(labels)
    majority = max(range(len(class_names)), key=lambda label: counts[label])
    majority_predictions = [majority] * len(labels)
    rng = random.Random(42)
    random_predictions = [rng.randrange(len(class_names)) for _ in labels]
    majority_metrics = compute_classification_metrics(labels, majority_predictions, class_names)
    random_metrics = compute_classification_metrics(labels, random_predictions, class_names)
    return {
        "split": "test",
        "num_images": len(rows),
        "class_support": {class_names[label]: counts[label] for label in range(len(class_names))},
        "majority": {
            "accuracy": majority_metrics["accuracy"],
            "macro_f1": majority_metrics["macro_f1"],
            "predicted_class": class_names[majority],
        },
        "random_uniform": {
            "accuracy": random_metrics["accuracy"],
            "macro_f1": random_metrics["macro_f1"],
            "seed": 42,
        },
    }


def compare_models(project_root: Path, dataset: str) -> ComparisonResult:
    dataset_config = load_dataset_config(dataset_config_path(project_root, dataset), project_root)
    dataset_reports = project_root / "reports" / dataset
    report_dirs = (
        sorted(path for path in dataset_reports.iterdir() if (path / "metrics.json").is_file())
        if dataset_reports.is_dir()
        else []
    )
    if not report_dirs:
        raise CommandError(f"{dataset_reports} 下没有评估报告；请先运行 evaluate")
    models: list[dict[str, Any]] = []
    fingerprints: set[str] = set()
    class_names: list[str] | None = None
    for report_dir in report_dirs:
        payload = _read_json(report_dir / "metrics.json")
        if payload.get("dataset") != dataset:
            raise CommandError(
                f"{report_dir} 属于数据集 {payload.get('dataset')!r}，不是 {dataset!r}"
            )
        fingerprint = str(payload.get("snapshot_fingerprint", ""))
        if not fingerprint:
            raise CommandError(f"{report_dir} 缺少快照指纹")
        fingerprints.add(fingerprint)
        if len(fingerprints) > 1:
            raise CommandError("拒绝比较不同数据快照的模型：" + ", ".join(sorted(fingerprints)))
        names = [str(item["name"]) for item in payload["metrics"]["per_class"]]
        if class_names is not None and class_names != names:
            raise CommandError("评估报告的类别表不一致")
        class_names = names
        cost_path = report_dir / "cost.json"
        cost = _read_json(cost_path) if cost_path.is_file() else {}
        model_info = payload["model"]
        models.append(
            {
                "name": str(model_info["name"]),
                "macro_f1": float(payload["metrics"]["macro_f1"]),
                "accuracy": float(payload["metrics"]["accuracy"]),
                "parameter_count": int(model_info["parameter_count"]),
                "package_size_bytes": int(model_info["package_size_bytes"]),
                "forward_ms_mean": cost.get("forward_ms_mean"),
                "forward_ms_median": cost.get("forward_ms_median"),
                "forward_ms_p95": cost.get("forward_ms_p95"),
                "device": cost.get("device"),
                "best_epoch": model_info.get("training_summary", {}).get("best_epoch"),
            }
        )
    if class_names is None:
        raise CommandError("没有可比较的评估报告")
    fingerprint = next(iter(fingerprints))
    snapshot_path = resolve_snapshot(
        project_root,
        dataset=dataset,
        processed_root=dataset_config.processed_root,
        fingerprint=fingerprint,
    )
    snapshot = load_snapshot(snapshot_path, project_root, verify_data=False)
    test_rows = [row for row in snapshot.rows if row["split"] == "test"]
    if not test_rows:
        raise CommandError("快照没有 test 划分，无法计算朴素基线")
    baselines = _baselines(test_rows, class_names)

    models.sort(key=lambda item: item["name"])
    ranked = sorted(
        models,
        key=lambda item: (item["macro_f1"], item["accuracy"], -item["parameter_count"]),
        reverse=True,
    )
    for index, item in enumerate(ranked, start=1):
        item["rank"] = index
    best = ranked[0]
    others = ranked[1:]
    conclusion = (
        f"在相同快照 `{fingerprint}` 的 test 划分上，{best['name']} 的宏 F1 最高"
        f"（{best['macro_f1']:.6f}），准确率 {best['accuracy']:.6f}，"
        f"参数量 {best['parameter_count']:,}，"
        f"单张前向均值 {best['forward_ms_mean']!s} ms。"
    )
    if others:
        other = others[0]
        conclusion += (
            f" 次优 {other['name']} 的宏 F1 为 {other['macro_f1']:.6f}；"
            f"其参数量 {other['parameter_count']:,}，"
            f"单张前向均值 {other['forward_ms_mean']!s} ms。"
        )
    conclusion += (
        f" 多数类基线宏 F1 为 {baselines['majority']['macro_f1']:.6f}，"
        f"均匀随机基线宏 F1 为 {baselines['random_uniform']['macro_f1']:.6f}。"
        " 模型选择只依据 val，test 仅用于本报告。"
    )
    comparison = {
        "format_version": 1,
        "dataset": dataset,
        "snapshot_fingerprint": fingerprint,
        "split": "test",
        "models": models,
        "ranking": [item["name"] for item in ranked],
        "best_model": best["name"],
        "baselines": baselines,
        "conclusion": conclusion,
    }
    lines = [
        f"# 对比报告：{dataset}",
        "",
        f"- 数据快照：`{fingerprint}`",
        "- 划分：`test`（相同数据、相同快照才允许比较）",
        "",
        "| 排名 | 模型 | 宏 F1 | 准确率 | 参数量 | 模型包字节 | 单张前向均值 ms | 设备 |",
        "|---:|---|---:|---:|---:|---:|---:|---|",
    ]
    for item in ranked:
        latency = (
            f"{item['forward_ms_mean']:.4f}"
            if isinstance(item["forward_ms_mean"], (int, float))
            else "n/a"
        )
        lines.append(
            f"| {item['rank']} | {item['name']} | {item['macro_f1']:.6f} | "
            f"{item['accuracy']:.6f} | {item['parameter_count']:,} | "
            f"{item['package_size_bytes']:,} | {latency} | {item['device'] or 'n/a'} |"
        )
    lines.extend(
        [
            "",
            "## 朴素基线",
            "",
            "| 基线 | 宏 F1 | 准确率 |",
            "|---|---:|---:|",
            f"| 多数类（{baselines['majority']['predicted_class']}） | "
            f"{baselines['majority']['macro_f1']:.6f} | "
            f"{baselines['majority']['accuracy']:.6f} |",
            f"| 均匀随机（seed=42） | "
            f"{baselines['random_uniform']['macro_f1']:.6f} | "
            f"{baselines['random_uniform']['accuracy']:.6f} |",
            "",
            "## 结论",
            "",
            conclusion,
            "",
            "> 单张前向耗时是模型前向的实测值，不包含读图/预处理；它会随设备波动，"
            "记录在同目录的 `cost.json`。评估指标本身不包含耗时。",
            "",
        ]
    )
    comparison_md = project_root / "reports" / dataset / "comparison.md"
    comparison_json = project_root / "reports" / dataset / "comparison.json"
    comparison_md.write_text("\n".join(lines), encoding="utf-8")
    comparison_json.write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (project_root / "reports" / dataset / "baselines.json").write_text(
        json.dumps(baselines, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return ComparisonResult(
        markdown_path=comparison_md,
        json_path=comparison_json,
        best_model=best["name"],
        best_macro_f1=float(best["macro_f1"]),
    )
