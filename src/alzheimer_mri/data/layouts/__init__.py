"""Layout registry and automatic discovery."""

from __future__ import annotations

import importlib
import pkgutil
from pathlib import Path

from alzheimer_mri.common.registry import Registry
from alzheimer_mri.data.layouts.base import (
    DiscoveredSample,
    Layout,
    LayoutRequest,
)

LAYOUTS: Registry[Layout] = Registry("layout")
_discovered = False


def register_layout(layout: Layout) -> Layout:
    return LAYOUTS.register(layout.name, layout)


def discover_layouts() -> None:
    global _discovered
    if _discovered:
        return
    for module_info in pkgutil.iter_modules([str(Path(__file__).parent)]):
        if module_info.name in {"base", "registry"}:
            continue
        importlib.import_module(f"{__name__}.{module_info.name}")
    _discovered = True


discover_layouts()

__all__ = [
    "LAYOUTS",
    "DiscoveredSample",
    "Layout",
    "LayoutRequest",
    "discover_layouts",
    "register_layout",
]
