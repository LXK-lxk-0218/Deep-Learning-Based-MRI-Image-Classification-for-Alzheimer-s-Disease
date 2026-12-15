"""compare command."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from alzheimer_mri.commands.registry import Command, register_command
from alzheimer_mri.common.paths import display_path
from alzheimer_mri.common.run import run_session
from alzheimer_mri.data.config import dataset_config_path, load_dataset_config
from alzheimer_mri.evaluate.comparison import compare_models

logger = logging.getLogger(__name__)


def configure(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dataset", required=True, help="数据集名称")


def run(args: argparse.Namespace, project_root: Path) -> int:
    dataset_config = load_dataset_config(
        dataset_config_path(project_root, args.dataset), project_root
    )
    with run_session(
        project_root,
        stage="compare",
        dataset=dataset_config.name,
        model="compare",
        config_fingerprint=dataset_config.fingerprint,
    ) as session:
        result = compare_models(project_root, dataset_config.name)
        session.add(
            best_model=result.best_model,
            best_macro_f1=result.best_macro_f1,
            comparison=display_path(result.markdown_path, project_root),
        )
        logger.info(
            "compare 完成：best=%s macro_f1=%.6f；报告=%s",
            result.best_model,
            result.best_macro_f1,
            display_path(result.markdown_path, project_root),
        )
    return 0


register_command(
    Command(
        name="compare",
        help="对同数据集同快照的评估报告做对比",
        configure=configure,
        handler=run,
    )
)
