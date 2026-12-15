from __future__ import annotations

import csv
import json
from pathlib import Path

from tests.helpers import MiniProject, make_image, run_script


def _only_run(project: MiniProject, stage: str) -> Path:
    root = project.root / "runs" / stage / project.dataset
    directories = sorted(path for path in root.iterdir() if path.is_dir())
    assert directories
    return directories[-1]


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_prepare_train_evaluate_predict_compare_smoke(
    mini_project: MiniProject,
) -> None:
    project = mini_project
    assert run_script(project, "prepare", "--dataset", "mini") == 0
    latest = json.loads((project.processed_root / "latest.json").read_text(encoding="utf-8"))
    assert latest["snapshot"]

    assert (
        run_script(
            project,
            "train",
            "--dataset",
            "mini",
            "--config",
            "configs/train/mini.yaml",
            "--epochs",
            "1",
            "--num-workers",
            "0",
        )
        == 0
    )
    train_run = _only_run(project, "train")
    assert (train_run / "model.pt").is_file()
    assert (train_run / "history.csv").is_file()
    assert (train_run / "curves.png").is_file()

    assert run_script(project, "evaluate", "--dataset", "mini") == 0
    report_dir = project.root / "reports" / "mini" / "small_cnn"
    report_path = report_dir / "report.md"
    metrics_path = report_dir / "metrics.json"
    assert report_path.is_file()
    report = report_path.read_text(encoding="utf-8")
    metrics = metrics_path.read_text(encoding="utf-8")
    assert "宏 F1" in report
    payload = json.loads(metrics)
    assert payload["split"] == "test"
    assert payload["snapshot_fingerprint"] == latest["fingerprint"]

    report_path.unlink()
    assert run_script(project, "evaluate", "--dataset", "mini") == 0
    assert report_path.read_text(encoding="utf-8") == report
    assert metrics_path.read_text(encoding="utf-8") == metrics

    assert run_script(project, "compare", "--dataset", "mini") == 0
    comparison = (project.root / "reports" / "mini" / "comparison.md").read_text(encoding="utf-8")
    assert "small_cnn" in comparison
    assert "朴素基线" in comparison

    assert (
        run_script(
            project,
            "predict",
            "--dataset",
            "mini",
            "--source",
            "data/raw/mini/test/Alpha",
        )
        == 0
    )
    predict_run = _only_run(project, "predict")
    predictions = _read_csv(predict_run / "predictions.csv")
    assert len(predictions) == 2
    assert all(row["status"] == "ok" for row in predictions)
    assert all(row["true_class"] == "Alpha" for row in predictions)
    assert (project.root / "reports" / "mini" / "small_cnn" / "cost.json").is_file()

    changed = project.raw_root / "test" / "Alpha" / "Alpha_0.png"
    make_image(changed, seed=4444)
    assert run_script(project, "evaluate", "--dataset", "mini") == 1
