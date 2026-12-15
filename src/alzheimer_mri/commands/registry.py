"""Command registration and automatic module discovery."""

from __future__ import annotations

import argparse
import importlib
import pkgutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from alzheimer_mri.common.registry import Registry

Handler = Callable[[argparse.Namespace, Path], int | None]


@dataclass(frozen=True)
class Command:
    name: str
    help: str
    configure: Callable[[argparse.ArgumentParser], None]
    handler: Handler


COMMANDS: Registry[Command] = Registry("command")
_discovered = False


def register_command(command: Command) -> Command:
    return COMMANDS.register(command.name, command)


def discover_commands() -> None:
    global _discovered
    if _discovered:
        return
    for module_info in pkgutil.iter_modules([str(Path(__file__).parent)]):
        if module_info.name == "registry":
            continue
        importlib.import_module(f"alzheimer_mri.commands.{module_info.name}")
    _discovered = True
