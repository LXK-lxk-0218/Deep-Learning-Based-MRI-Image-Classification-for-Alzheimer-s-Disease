from __future__ import annotations

import json

import pytest
from tests.helpers import MiniProject, run_script

from alzheimer_mri.common.errors import CommandError
from alzheimer_mri.data.snapshot.io import load_snapshot
from alzheimer_mri.evaluate.comparison import compare_models
from alzheimer_mri.metrics import compute_classification_metrics


def _write_report(
    project: MiniProject,
    *,
    model: str,
    fingerprint: str,
    metrics: dict,
    forward_ms: float,
) -> None:
    directory = project.root / "reports" / project.dataset / model
    directory.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": 1,
        "dataset": project.dataset,
        "split": "test",
        "snapshot_fingerprint": fingerprint,
        "metrics": metrics,
        "model": {
            "name": model,
            "parameter_count": 100,
            "package_size_bytes": 400,
            "training_summary": {"best_epoch": 1},
        },
    }
    (directory / "metrics.json").write_text(
        json.dumps(payload, ensure_ascii=False), encoding="utf-8"
    )
    (directory / "cost.json").write_text(
        json.dumps(
            {
                "device": "cpu",
                "forward_ms_mean": forward_ms,
                "forward_ms_median": forward_ms,
                "forward_ms_p95": forward_ms,
            }
        ),
        encoding="utf-8",
    )


def test_compare_requires_one_snapshot_and_reports_baselines(
    mini_project: MiniProject,
) -> None:
    project = mini_project
    assert run_script(project, "prepare", "--dataset", "mini") == 0
    latest = json.loads((project.processed_root / "latest.json").read_text(encoding="utf-8"))
    snapshot = load_snapshot(project.processed_root / latest["snapshot"], project.root)
    test_rows = [row for row in snapshot.rows if row["split"] == "test"]
    labels = [int(row["label"]) for row in test_rows]
    class_names = list(project.class_names)
    perfect = compute_classification_metrics(labels, labels, class_names)
    shifted = compute_classification_metrics(
        labels, [(label + 1) % len(class_names) for label in labels], class_names
    )
    _write_report(
        project,
        model="model-a",
        fingerprint=latest["fingerprint"],
        metrics=perfect,
        forward_ms=1.0,
    )
    _write_report(
        project,
        model="model-b",
        fingerprint=latest["fingerprint"],
        metrics=shifted,
        forward_ms=2.0,
    )
    result = compare_models(project.root, project.dataset)
    assert result.best_model == "model-a"
    payload = json.loads(result.json_path.read_text(encoding="utf-8"))
    assert payload["ranking"] == ["model-a", "model-b"]
    assert "majority" in payload["baselines"]
    assert result.markdown_path.is_file()


def test_compare_refuses_reports_from_different_snapshots(
    mini_project: MiniProject,
) -> None:
    project = mini_project
    assert run_script(project, "prepare", "--dataset", "mini") == 0
    latest = json.loads((project.processed_root / "latest.json").read_text(encoding="utf-8"))
    class_names = list(project.class_names)
    metrics = compute_classification_metrics([0, 1, 2], [0, 1, 2], class_names)
    _write_report(
        project,
        model="model-a",
        fingerprint=latest["fingerprint"],
        metrics=metrics,
        forward_ms=1.0,
    )
    _write_report(
        project,
        model="model-b",
        fingerprint="f" * 64,
        metrics=metrics,
        forward_ms=2.0,
    )
    with pytest.raises(CommandError, match="不同数据快照"):
        compare_models(project.root, project.dataset)
