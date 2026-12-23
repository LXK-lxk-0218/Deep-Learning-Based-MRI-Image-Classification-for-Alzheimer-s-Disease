"""Capture real command output for the individual report figures."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "report_figures" / "raw"
ENV = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")

RUNS = {
    "small_cnn": "runs/train/alzheimer_mri/20261215-111158-small_cnn",
    "resnet18": "runs/train/alzheimer_mri/20261215-111307-resnet18",
}


def run(command: list[str], *, tail: int | None = None) -> str:
    completed = subprocess.run(
        command,
        cwd=ROOT,
        env=ENV,
        text=True,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
    )
    body = (completed.stdout or "") + (completed.stderr or "")
    lines = body.rstrip("\n").splitlines()
    if tail is not None:
        lines = lines[-tail:]
    return "\n".join(lines)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    py = sys.executable
    figures: list[dict[str, object]] = []

    figures.append(
        {
            "file": "fig-env.txt",
            "title": "PowerShell — 版本与统一入口",
            "command": "py -3.13 -m alzheimer_mri --version; mri-cls --help",
            "body": run([py, "-m", "alzheimer_mri", "--version"]).strip()
            + "\n\n"
            + run([py, "-m", "alzheimer_mri", "--help"]),
        }
    )

    figures.append(
        {
            "file": "fig-prepare.txt",
            "title": "PowerShell — mri-cls prepare --dataset alzheimer_mri",
            "command": "mri-cls prepare --dataset alzheimer_mri",
            "body": run(["mri-cls", "prepare", "--dataset", "alzheimer_mri"], tail=12),
        }
    )

    figures.append(
        {
            "file": "fig-catalog.txt",
            "title": "PowerShell — mri-cls catalog",
            "command": "mri-cls catalog",
            "body": run(["mri-cls", "catalog"]),
        }
    )

    broken = ROOT / "configs" / "train" / "_broken_demo.yaml"
    original = (ROOT / "configs" / "train" / "small_cnn.yaml").read_text(encoding="utf-8")
    broken.write_text(original.replace("seed: 42", "seeed: 42", 1), encoding="utf-8")
    try:
        error_text = run(
            [
                "mri-cls",
                "train",
                "--dataset",
                "alzheimer_mri",
                "--config",
                "configs/train/_broken_demo.yaml",
                "--epochs",
                "1",
            ]
        )
    finally:
        broken.unlink(missing_ok=True)
    figures.append(
        {
            "file": "fig-config-error.txt",
            "title": "PowerShell — 故意写错配置键，启动即报错",
            "command": "mri-cls train --config configs/train/_broken_demo.yaml",
            "body": error_text,
        }
    )

    figures.append(
        {
            "file": "fig-quality-gate.txt",
            "title": "PowerShell — py -3.13 scripts/quality_gate.py",
            "command": "py -3.13 scripts/quality_gate.py",
            "body": run([py, "scripts/quality_gate.py"]),
        }
    )

    predict_cmd = [
        "mri-cls",
        "predict",
        "--run",
        RUNS["resnet18"],
        "--source",
        "data/raw/alzheimer_mri/test/Mild_Demented",
        "--device",
        "cpu",
    ]
    predict_text = run(predict_cmd)
    figure_body = predict_text + "\n\n> Get-Content predictions.csv -TotalCount 5\n"
    predictions = ROOT / "runs" / "predict" / "alzheimer_mri"
    latest = sorted(
        (path for path in predictions.iterdir() if path.is_dir()),
        key=lambda path: path.name,
        reverse=True,
    )[0]
    head = (latest / "predictions.csv").read_text(encoding="utf-8").splitlines()[:5]
    figure_body += "\n".join(head)
    figures.append(
        {
            "file": "fig-predict.txt",
            "title": "PowerShell — 对文件夹批量推理",
            "command": "mri-cls predict --run ... --source data/raw/alzheimer_mri/test/Mild_Demented",
            "body": figure_body,
        }
    )

    figures.append(
        {
            "file": "fig-architecture-tests.txt",
            "title": "PowerShell — 架构测试",
            "command": "py -3.13 -m pytest tests/architecture -v --no-header",
            "body": run([py, "-m", "pytest", "tests/architecture", "-v", "--no-header"]),
        }
    )

    for figure in figures:
        target = OUT / str(figure["file"])
        target.write_text(
            f"TITLE: {figure['title']}\nCOMMAND: {figure['command']}\n\n{figure['body']}\n",
            encoding="utf-8",
        )
        print(f"wrote {target.name} ({len(str(figure['body']).splitlines())} lines)")

    (OUT / "index.json").write_text(
        json.dumps(
            [{"file": f["file"], "title": f["title"], "command": f["command"]} for f in figures],
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
