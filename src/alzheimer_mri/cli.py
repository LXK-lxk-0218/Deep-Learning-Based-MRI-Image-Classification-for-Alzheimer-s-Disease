"""Unified command line entry point."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from alzheimer_mri import __version__
from alzheimer_mri.commands.registry import COMMANDS, discover_commands
from alzheimer_mri.common.errors import ProjectError
from alzheimer_mri.common.paths import find_project_root
from alzheimer_mri.common.plugins import load_plugins
from alzheimer_mri.common.run import set_invocation


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mri-cls",
        description="阿尔茨海默病 MRI 图像分类工程化项目",
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=None,
        help="项目根目录；默认从当前目录向上寻找 pyproject.toml",
    )
    parser.add_argument("--version", action="version", version=__version__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name, command in COMMANDS.items():
        subparser = subparsers.add_parser(name, help=command.help)
        command.configure(subparser)
        subparser.set_defaults(handler=command.handler)
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    try:
        discover_commands()
        load_plugins()
    except ProjectError as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 1
    parser = build_parser()
    args = parser.parse_args(arguments)
    project_root = (
        Path(args.project_root).resolve() if args.project_root is not None else find_project_root()
    )
    if not (project_root / "pyproject.toml").is_file():
        print(f"错误: {project_root} 不是项目根目录（缺少 pyproject.toml）", file=sys.stderr)
        return 1
    set_invocation(["mri-cls", *arguments])
    try:
        result = args.handler(args, project_root)
    except ProjectError as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("已中断", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"错误: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return int(result or 0)


if __name__ == "__main__":
    raise SystemExit(main())
