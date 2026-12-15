from __future__ import annotations

from collections import Counter

import pytest

from alzheimer_mri.common.errors import DataError
from alzheimer_mri.data.splits import SPLITS

RATIOS = {"train": 0.7, "val": 0.15, "test": 0.15}
NAMES = ("train", "val", "test")


def _rows() -> list[dict[str, str]]:
    return [
        {
            "path": f"class{index % 3}/{index}.png",
            "class_name": f"class{index % 3}",
            "label": str(index % 3),
            "source_split": "",
        }
        for index in range(60)
    ]


def test_random_split_is_seeded_and_balanced_by_configured_ratio() -> None:
    strategy = SPLITS.get("random")
    first = strategy.assign(_rows(), ratios=RATIOS, seed=7, split_names=NAMES)
    second = strategy.assign(_rows(), ratios=RATIOS, seed=7, split_names=NAMES)
    assert first == second
    counts = Counter(first)
    assert sum(counts.values()) == 60
    assert counts["train"] > counts["val"]
    assert abs(counts["val"] - counts["test"]) <= 1


def test_stratified_split_keeps_every_class_in_every_split() -> None:
    strategy = SPLITS.get("stratified")
    rows = _rows()
    assigned = strategy.assign(rows, ratios=RATIOS, seed=7, split_names=NAMES)
    per_class = Counter(
        (row["class_name"], split) for row, split in zip(rows, assigned, strict=True)
    )
    for class_name in {"class0", "class1", "class2"}:
        for split in NAMES:
            assert per_class[(class_name, split)] > 0


def test_source_split_requires_a_source_label() -> None:
    strategy = SPLITS.get("source")
    with pytest.raises(DataError):
        strategy.assign(_rows(), ratios=RATIOS, seed=7, split_names=NAMES)


def test_source_split_preserves_labels() -> None:
    strategy = SPLITS.get("source")
    rows = [
        {"path": "a.png", "class_name": "a", "label": "0", "source_split": "train"},
        {"path": "b.png", "class_name": "a", "label": "0", "source_split": "test"},
    ]
    assert strategy.assign(rows, ratios=RATIOS, seed=7, split_names=NAMES) == [
        "train",
        "test",
    ]
