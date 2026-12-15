"""Project-root and path helpers."""

from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path


def find_project_root(start: Path | None = None) -> Path:
    """Find the nearest ancestor containing pyproject.toml, else the CWD."""

    current = (start or Path.cwd()).resolve()
    for candidate in (current, *current.parents):
        if (candidate / "pyproject.toml").is_file():
            return candidate
    return Path(os.getcwd()).resolve()


def resolve_project_path(project_root: Path, value: str | Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return (project_root / path).resolve()


def display_path(path: Path, project_root: Path | None = None) -> str:
    path = Path(path)
    if project_root is not None:
        try:
            return path.resolve().relative_to(project_root.resolve()).as_posix()
        except ValueError:
            pass
    return path.as_posix()


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def utc_stamp() -> str:
    return datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
