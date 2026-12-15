"""catalog command: show all auto-registered extension points."""

from __future__ import annotations

import argparse
from pathlib import Path

from alzheimer_mri.commands.registry import COMMANDS, Command, register_command
from alzheimer_mri.data.checks import CHECKS
from alzheimer_mri.data.layouts import LAYOUTS
from alzheimer_mri.data.splits import SPLITS
from alzheimer_mri.models.manifest import load_models_manifest
from alzheimer_mri.train.augmentations import AUGMENTATIONS


def configure(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--models", help="模型清单路径；默认 configs/models.yaml")


def run(args: argparse.Namespace, project_root: Path) -> int:
    models = load_models_manifest(
        project_root,
        Path(args.models) if args.models else None,
    )
    print("commands:")
    for name in COMMANDS.names():
        print(f"  {name}")
    print("layouts:")
    for name, layout in LAYOUTS.items():
        print(
            f"  {name}  provides_splits={layout.provides_splits}  "
            f"uses_filename_prefixes={layout.uses_filename_prefixes}"
        )
    print("checks:")
    for name, check in CHECKS.items():
        print(f"  {name}  fields={','.join(check.fields)}")
    print("splits:")
    for name, strategy in SPLITS.items():
        print(f"  {name}  requires_source_split={strategy.requires_source_split}")
    print("augmentations:")
    for name in AUGMENTATIONS.names():
        print(f"  {name}")
    print("models:")
    for name, entry in sorted(models.entries.items()):
        print(
            f"  {name}  enabled={entry.enabled}  channels={entry.input_channels}  "
            f"module={entry.module}"
        )
    if models.entries:
        print("catalog 完成")
    return 0


register_command(
    Command(
        name="catalog",
        help="列出所有已注册的命令、布局、检查、划分、增强和模型",
        configure=configure,
        handler=run,
    )
)
