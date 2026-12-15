"""train command."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

from alzheimer_mri.commands.registry import Command, register_command
from alzheimer_mri.common.paths import display_path, resolve_project_path
from alzheimer_mri.common.run import run_session
from alzheimer_mri.data.config import dataset_config_path, load_dataset_config
from alzheimer_mri.data.snapshot.io import load_snapshot, resolve_snapshot_argument
from alzheimer_mri.train.config import load_train_config
from alzheimer_mri.train.trainer import train_model

logger = logging.getLogger(__name__)


def configure(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dataset", required=True, help="数据集名称")
    parser.add_argument("--config", required=True, help="训练配置路径")
    parser.add_argument("--snapshot", help="快照路径或指纹；默认 latest")
    parser.add_argument("--models", help="模型清单路径；默认 configs/models.yaml")
    parser.add_argument("--epochs", type=int, help="覆盖训练轮数")
    parser.add_argument("--batch-size", type=int, help="覆盖 batch size")
    parser.add_argument("--num-workers", type=int, help="覆盖 DataLoader workers")
    parser.add_argument("--lr", type=float, help="覆盖学习率")
    parser.add_argument("--seed", type=int, help="覆盖随机种子")
    parser.add_argument("--input-height", type=int, help="覆盖输入高度")
    parser.add_argument("--input-width", type=int, help="覆盖输入宽度")
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        help="覆盖 device",
    )


def run(args: argparse.Namespace, project_root: Path) -> int:
    dataset = load_dataset_config(dataset_config_path(project_root, args.dataset), project_root)
    overrides: dict[str, Any] = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "lr": args.lr,
        "seed": args.seed,
        "input_height": args.input_height,
        "input_width": args.input_width,
        "device": args.device,
    }
    models_path = resolve_project_path(project_root, args.models) if args.models else None
    config = load_train_config(
        resolve_project_path(project_root, args.config),
        project_root,
        models_manifest_path=models_path,
        overrides=overrides,
    )
    with run_session(
        project_root,
        stage="train",
        dataset=dataset.name,
        model=config.model,
        config_fingerprint=config.fingerprint,
    ) as session:
        snapshot_path = resolve_snapshot_argument(
            project_root,
            dataset=dataset.name,
            processed_root=dataset.processed_root,
            value=args.snapshot,
        )
        snapshot = load_snapshot(
            snapshot_path,
            project_root,
            verify_data=True,
        )
        if snapshot.dataset != dataset.name:
            raise RuntimeError(f"快照属于 {snapshot.dataset!r}，不是 {dataset.name!r}")
        session.add(
            snapshot_fingerprint=snapshot.fingerprint,
            train_config=display_path(config.path, project_root),
            models_manifest=display_path(models_path, project_root) if models_path else None,
        )
        result = train_model(
            config,
            dataset,
            snapshot,
            project_root=project_root,
            run_dir=session.path,
        )
        session.add(
            model_package=display_path(result.package_path, project_root),
            best_epoch=result.best_epoch,
            best_val_loss=result.best_val_loss,
            best_val_accuracy=result.best_val_accuracy,
            epochs_run=result.epochs_run,
            early_stopped=result.early_stopped,
            device=result.device,
            parameter_count=result.parameter_count,
        )
        logger.info(
            "train 完成：model=%s，best_epoch=%d，best_val_loss=%.6f，包=%s",
            config.model,
            result.best_epoch,
            result.best_val_loss,
            display_path(result.package_path, project_root),
        )
    return 0


register_command(
    Command(
        name="train",
        help="训练模型并写出自包含模型包",
        configure=configure,
        handler=run,
    )
)
