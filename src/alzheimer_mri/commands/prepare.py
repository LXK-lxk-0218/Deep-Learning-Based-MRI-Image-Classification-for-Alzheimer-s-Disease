"""prepare command."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from alzheimer_mri.commands.registry import Command, register_command
from alzheimer_mri.common.paths import display_path
from alzheimer_mri.common.run import run_session
from alzheimer_mri.data.config import dataset_config_path, load_dataset_config
from alzheimer_mri.data.pipeline import prepare_dataset

logger = logging.getLogger(__name__)


def configure(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dataset", required=True, help="数据集名称")


def run(args: argparse.Namespace, project_root: Path) -> int:
    config = load_dataset_config(dataset_config_path(project_root, args.dataset), project_root)
    with run_session(
        project_root,
        stage="prepare",
        dataset=config.name,
        model="prepare",
        config_fingerprint=config.fingerprint,
    ) as session:
        result = prepare_dataset(config, project_root, run_id=session.path.name)
        session.add(
            snapshot_fingerprint=result.fingerprint,
            snapshot_path=display_path(result.snapshot_path, project_root),
            total=result.total,
            split_counts=result.split_counts,
            class_counts=result.class_counts,
            excluded=result.excluded,
            warnings=result.warnings,
        )
        logger.info(
            "prepare 完成：total=%d，fingerprint=%s，快照=%s",
            result.total,
            result.fingerprint,
            display_path(result.snapshot_path, project_root),
        )
    return 0


register_command(
    Command(
        name="prepare",
        help="扫描数据、检查、划分并发布快照",
        configure=configure,
        handler=run,
    )
)
