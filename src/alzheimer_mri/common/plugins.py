"""Load optional plugin modules declared through entry points."""

from __future__ import annotations

import importlib.metadata
from typing import Any

from alzheimer_mri.common.errors import ProjectError

PLUGIN_ENTRY_POINT_GROUP = "alzheimer_mri.plugins"
_loaded = False


def load_plugins(*, reload: bool = False) -> list[str]:
    """Import plugin entry point modules once.

    A plugin module registers its components through the public register
    helpers exposed by the data and command packages.
    """

    global _loaded
    if _loaded and not reload:
        return []
    entry_points = importlib.metadata.entry_points()
    selected = (
        entry_points.select(group=PLUGIN_ENTRY_POINT_GROUP)
        if hasattr(entry_points, "select")
        else [ep for ep in entry_points if ep.group == PLUGIN_ENTRY_POINT_GROUP]
    )
    loaded: list[str] = []
    for entry_point in selected:
        try:
            module: Any = entry_point.load()
        except Exception as exc:  # pragma: no cover - exercised with a fake entry point
            raise ProjectError(
                f"插件 {entry_point.name!r} 加载失败：{type(exc).__name__}: {exc}"
            ) from exc
        loaded.append(str(module.__name__ if hasattr(module, "__name__") else entry_point.name))
    _loaded = True
    return loaded
