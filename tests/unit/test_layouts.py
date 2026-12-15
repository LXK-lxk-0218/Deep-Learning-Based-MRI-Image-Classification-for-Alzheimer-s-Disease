from __future__ import annotations

from pathlib import Path

from alzheimer_mri.data.layouts import LAYOUTS
from alzheimer_mri.data.layouts.base import LayoutRequest


def _touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")


def test_folder_layout_keeps_unknown_classes_and_reports_direct_files(
    tmp_path: Path,
) -> None:
    root = tmp_path / "data"
    _touch(root / "Alpha" / "a.png")
    _touch(root / "Unknown" / "u.png")
    _touch(root / "loose.png")
    layout = LAYOUTS.get("folder")
    request = LayoutRequest(
        extensions=frozenset({".png"}),
        class_labels={"Alpha": 0},
        split_dirs={},
        filename_prefixes={},
    )
    found = {sample.path: sample for sample in layout.discover(root, request)}
    assert found["Alpha/a.png"].class_name == "Alpha"
    assert found["Alpha/a.png"].label == 0
    assert found["Unknown/u.png"].class_name == "Unknown"
    assert found["Unknown/u.png"].label == -1
    assert found["loose.png"].label == -1


def test_filename_layout_uses_prefix_and_keeps_unknown(
    tmp_path: Path,
) -> None:
    root = tmp_path / "data"
    _touch(root / "cat_001.png")
    _touch(root / "dog_001.png")
    _touch(root / "bird_001.png")
    layout = LAYOUTS.get("filename")
    request = LayoutRequest(
        extensions=frozenset({".png"}),
        class_labels={"Cat": 0, "Dog": 1},
        split_dirs={},
        filename_prefixes={"cat": "Cat", "dog": "Dog"},
    )
    found = {sample.path: sample for sample in layout.discover(root, request)}
    assert found["cat_001.png"].class_name == "Cat"
    assert found["cat_001.png"].label == 0
    assert found["dog_001.png"].label == 1
    assert found["bird_001.png"].class_name == "bird"
    assert found["bird_001.png"].label == -1


def test_split_folder_layout_preserves_source_split(tmp_path: Path) -> None:
    root = tmp_path / "data"
    _touch(root / "train" / "Alpha" / "a.png")
    _touch(root / "val" / "Alpha" / "b.png")
    _touch(root / "test" / "Alpha" / "c.png")
    layout = LAYOUTS.get("split_folder")
    request = LayoutRequest(
        extensions=frozenset({".png"}),
        class_labels={"Alpha": 0},
        split_dirs={"train": "train", "val": "val", "test": "test"},
        filename_prefixes={},
    )
    found = {sample.path: sample for sample in layout.discover(root, request)}
    assert found["train/Alpha/a.png"].source_split == "train"
    assert found["val/Alpha/b.png"].source_split == "val"
    assert found["test/Alpha/c.png"].source_split == "test"
