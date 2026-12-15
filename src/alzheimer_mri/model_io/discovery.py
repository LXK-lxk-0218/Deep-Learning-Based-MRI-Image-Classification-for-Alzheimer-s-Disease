"""Resolve model packages and find the latest training run for one dataset."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from alzheimer_mri.common.errors import CommandError, ModelPackageError
from alzheimer_mri.common.yaml_io import load_yaml_mapping
from alzheimer_mri.model_io.package import PACKAGE_FILENAME


def resolve_package(path: str | Path, project_root: Path) -> Path:
    target = Path(path)
    if not target.is_absolute():
        target = (project_root / target).resolve()
    if target.is_dir() and (target / PACKAGE_FILENAME).is_file():
        return target / PACKAGE_FILENAME
    if target.is_file():
        return target
    raise ModelPackageError(f"找不到模型包：{target}")


def find_latest_train_run(project_root: Path, dataset: str) -> Path:
    """Search only runs/train/<dataset>; never cross dataset boundaries."""

    dataset_root = project_root / "runs" / "train" / dataset
    if not dataset_root.is_dir():
        raise CommandError(
            f"找不到数据集 {dataset!r} 的训练记录：{dataset_root}；请先训练或显式指定 --run"
        )
    for run_dir in sorted(
        (path for path in dataset_root.iterdir() if path.is_dir()),
        key=lambda path: path.name,
        reverse=True,
    ):
        if not (run_dir / PACKAGE_FILENAME).is_file():
            continue
        run_yaml = run_dir / "run.yaml"
        if run_yaml.is_file():
            try:
                record: dict[str, Any] = load_yaml_mapping(run_yaml, label=str(run_yaml))
            except Exception:
                continue
            if record.get("status") != "success":
                continue
        return run_dir / PACKAGE_FILENAME
    raise CommandError(f"数据集 {dataset!r} 没有成功的训练模型包；请先完成 train")
