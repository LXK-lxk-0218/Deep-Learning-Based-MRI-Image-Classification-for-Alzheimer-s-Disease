"""predict command."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import torch

from alzheimer_mri.commands.registry import Command, register_command
from alzheimer_mri.common.errors import CommandError, InputValidationError
from alzheimer_mri.common.paths import display_path, resolve_project_path
from alzheimer_mri.common.run import run_session
from alzheimer_mri.infer.predictor import predict
from alzheimer_mri.model_io.discovery import (
    find_latest_train_run,
    resolve_package,
)
from alzheimer_mri.model_io.package import load_model_package

logger = logging.getLogger(__name__)


def configure(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--run", help="模型包文件或训练运行目录")
    parser.add_argument("--dataset", help="数据集；省略时从模型包读取")
    parser.add_argument("--source", required=True, help="单张图或文件夹")
    parser.add_argument("--snapshot", help="用于查真实类别的快照路径或指纹")
    parser.add_argument("--output", help="predictions.csv 输出路径")
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="推理设备",
    )
    parser.add_argument("--batch-size", type=int, default=32, help="推理 batch size")


def run(args: argparse.Namespace, project_root: Path) -> int:
    if not args.run and not args.dataset:
        raise CommandError("请提供 --run，或提供 --dataset 以选择该数据集的最新训练包")
    if args.run:
        package_path = resolve_package(args.run, project_root)
    else:
        package_path = find_latest_train_run(project_root, args.dataset)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise CommandError("推理要求 cuda，但没有可用 GPU")
    package = load_model_package(package_path, device=device)
    if args.dataset and args.dataset != package.dataset:
        raise CommandError(f"模型包属于数据集 {package.dataset!r}，不是 {args.dataset!r}")
    source = resolve_project_path(project_root, args.source)
    with run_session(
        project_root,
        stage="predict",
        dataset=package.dataset,
        model=package.model_name,
        config_fingerprint=str(package.payload.get("config_fingerprint") or "") or None,
    ) as session:
        session.add(
            snapshot_fingerprint=package.snapshot_fingerprint,
            source=display_path(source, project_root),
            device=device,
        )
        output = (
            resolve_project_path(project_root, args.output)
            if args.output
            else session.path / "predictions.csv"
        )
        result = predict(
            package,
            source=source,
            output_path=output,
            project_root=project_root,
            snapshot=args.snapshot,
            batch_size=args.batch_size,
        )
        session.add(
            predictions=display_path(result.output_path, project_root),
            total=result.total,
            valid=result.valid,
            errors=result.errors,
        )
        if result.valid == 0:
            raise InputValidationError(
                f"所有 {result.total} 个输入都未通过校验；详见 {result.output_path}"
            )
        logger.info(
            "predict 完成：valid=%d，errors=%d；结果=%s",
            result.valid,
            result.errors,
            display_path(result.output_path, project_root),
        )
    return 0


register_command(
    Command(
        name="predict",
        help="从模型包推理单张图或文件夹",
        configure=configure,
        handler=run,
    )
)
