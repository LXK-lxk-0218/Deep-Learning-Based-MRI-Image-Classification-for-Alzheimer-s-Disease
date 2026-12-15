"""Split strategy registry and automatic discovery."""

from __future__ import annotations

import importlib
import pkgutil
from pathlib import Path

from alzheimer_mri.common.registry import Registry
from alzheimer_mri.data.splits.base import SplitStrategy

SPLITS: Registry[SplitStrategy] = Registry("split method")
_discovered = False


def register_split(strategy: SplitStrategy) -> SplitStrategy:
    return SPLITS.register(strategy.name, strategy)


def discover_splits() -> None:
    global _discovered
    if _discovered:
        return
    for module_info in pkgutil.iter_modules([str(Path(__file__).parent)]):
        if module_info.name in {"base"}:
            continue
        importlib.import_module(f"{__name__}.{module_info.name}")
    _discovered = True


discover_splits()

__all__ = [
    "SPLITS",
    "SplitStrategy",
    "discover_splits",
    "register_split",
]
