"""evaluate command."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from alzheimer_mri.commands.registry import Command, register_command
from alzheimer_mri.common.errors import CommandError
from alzheimer_mri.common.paths import display_path
from alzheimer_mri.common.run import run_session
from alzheimer_mri.data.config import dataset_config_path, load_dataset_config
from alzheimer_mri.evaluate.evaluation import evaluate_model
from alzheimer_mri.model_io.discovery import (
    find_latest_train_run,
    resolve_package,
)
from alzheimer_mri.model_io.package import load_model_package

logger = logging.getLogger(__name__)


def configure(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--run", help="模型包文件或训练运行目录")
    parser.add_argument("--dataset", help="数据集；省略时从模型包读取")
    parser.add_argument("--snapshot", help="快照路径或指纹；默认 latest")
    parser.add_argument("--split", default="test", help="评估划分，默认 test")
    parser.add_argument("--batch-size", type=int, default=32, help="推理 batch size")
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="评估设备",
    )


def run(args: argparse.Namespace, project_root: Path) -> int:
    if not args.run and not args.dataset:
        raise CommandError("请提供 --run，或提供 --dataset 以选择该数据集的最新训练包")
    if args.run:
        package_path = resolve_package(args.run, project_root)
    else:
        package_path = find_latest_train_run(project_root, args.dataset)
    package = load_model_package(package_path, device="cpu")
    if args.dataset and args.dataset != package.dataset:
        raise CommandError(f"模型包属于数据集 {package.dataset!r}，不是 {args.dataset!r}")
    dataset_config = load_dataset_config(
        dataset_config_path(project_root, package.dataset), project_root
    )
    with run_session(
        project_root,
        stage="evaluate",
        dataset=package.dataset,
        model=package.model_name,
        config_fingerprint=dataset_config.fingerprint,
    ) as session:
        session.add(
            snapshot_fingerprint=package.snapshot_fingerprint,
            training_config_fingerprint=str(package.payload.get("config_fingerprint") or ""),
            split=args.split,
        )
        result = evaluate_model(
            package_path=package_path,
            project_root=project_root,
            run_dir=session.path,
            split=args.split,
            device=args.device,
            batch_size=args.batch_size,
            snapshot=args.snapshot,
        )
        session.add(
            accuracy=result.metrics["metrics"]["accuracy"],
            macro_f1=result.metrics["metrics"]["macro_f1"],
            num_images=result.num_images,
            report=display_path(result.report_path, project_root),
            published_dir=display_path(result.published_dir, project_root),
        )
        logger.info(
            "evaluate 完成：%s accuracy=%.6f macro_f1=%.6f；报告=%s",
            package.model_name,
            result.metrics["metrics"]["accuracy"],
            result.metrics["metrics"]["macro_f1"],
            display_path(result.report_path, project_root),
        )
    return 0


register_command(
    Command(
        name="evaluate",
        help="仅在 test 上最终评估模型包并发布报告",
        configure=configure,
        handler=run,
    )
)
