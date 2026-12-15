"""Layout contracts and shared filesystem helpers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

UNCLASSIFIED_CLASS = "__unclassified__"


@dataclass(frozen=True)
class LayoutRequest:
    extensions: frozenset[str]
    class_labels: Mapping[str, int]
    split_dirs: Mapping[str, str]
    filename_prefixes: Mapping[str, str]


@dataclass(frozen=True)
class DiscoveredSample:
    path: str
    class_name: str
    label: int
    source_split: str


class Layout(Protocol):
    name: str
    provides_splits: bool
    uses_filename_prefixes: bool

    def discover(self, root: Path, request: LayoutRequest) -> list[DiscoveredSample]: ...


def is_image_file(path: Path, extensions: frozenset[str]) -> bool:
    return path.is_file() and path.suffix.lower() in extensions


def relative_path(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def unclassified_sample(path: Path, root: Path, source_split: str) -> DiscoveredSample:
    return DiscoveredSample(
        path=relative_path(path, root),
        class_name=UNCLASSIFIED_CLASS,
        label=-1,
        source_split=source_split,
    )


def images_under(directory: Path, extensions: frozenset[str]) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(path for path in directory.rglob("*") if is_image_file(path, extensions))


def direct_images(directory: Path, extensions: frozenset[str]) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(path for path in directory.iterdir() if is_image_file(path, extensions))


def class_directories(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(path for path in directory.iterdir() if path.is_dir())


def class_for_folder(name: str, labels: Mapping[str, int]) -> tuple[str, int]:
    return name, labels.get(name, -1)


def class_for_filename(
    path: Path,
    prefixes: Mapping[str, str],
    labels: Mapping[str, int],
) -> tuple[str, int]:
    prefix = path.stem.split("_", 1)[0].lower()
    class_name = prefixes.get(prefix, prefix or UNCLASSIFIED_CLASS)
    return class_name, labels.get(class_name, -1)
