from __future__ import annotations

import importlib.metadata
import types
from pathlib import Path

from alzheimer_mri.cli import build_parser, main
from alzheimer_mri.commands.registry import COMMANDS, Command, register_command
from alzheimer_mri.common.plugins import load_plugins

ROOT = Path(__file__).resolve().parents[2]


def test_catalog_lists_all_extension_points(capsys) -> None:
    assert main(["--project-root", str(ROOT), "catalog"]) == 0
    output = capsys.readouterr().out
    for expected in (
        "commands:",
        "layouts:",
        "checks:",
        "splits:",
        "augmentations:",
        "models:",
        "split_folder",
        "image_spec",
        "resnet18",
    ):
        assert expected in output


def test_plugin_entry_point_can_add_a_command_without_editing_cli(
    monkeypatch,
    capsys,
) -> None:
    plugin_name = "plugin-demo"

    def configure(parser) -> None:
        parser.add_argument("--answer", type=int, required=True)

    def handler(args, project_root) -> int:
        del project_root
        print(f"plugin={args.answer}")
        return 0

    def fake_load():
        if plugin_name not in COMMANDS:
            register_command(
                Command(
                    name=plugin_name,
                    help="plugin command registered by an entry point",
                    configure=configure,
                    handler=handler,
                )
            )
        return types.SimpleNamespace(__name__="fake_plugin")

    class FakeEntryPoint:
        name = "fake-plugin"

        def load(self):
            return fake_load()

    class FakeEntryPoints:
        def select(self, group: str):
            assert group == "alzheimer_mri.plugins"
            return [FakeEntryPoint()]

    monkeypatch.setattr(importlib.metadata, "entry_points", lambda: FakeEntryPoints())
    load_plugins(reload=True)
    parser = build_parser()
    args = parser.parse_args([plugin_name, "--answer", "7"])
    assert args.handler(args, ROOT) == 0
    assert "plugin=7" in capsys.readouterr().out
    assert main(["--project-root", str(ROOT), "catalog"]) == 0
    assert plugin_name in capsys.readouterr().out
