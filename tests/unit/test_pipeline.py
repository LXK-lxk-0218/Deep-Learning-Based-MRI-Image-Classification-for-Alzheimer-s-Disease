from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
from PIL import Image
from tests.helpers import MiniProject, make_image, run_script, write_yaml

from alzheimer_mri.common.errors import SnapshotError
from alzheimer_mri.data.config import dataset_config_path, load_dataset_config
from alzheimer_mri.data.snapshot.io import load_snapshot


def _latest(project: MiniProject) -> dict:
    return json.loads((project.processed_root / "latest.json").read_text(encoding="utf-8"))


def test_prepare_publishes_counts_and_stats(mini_project: MiniProject) -> None:
    assert run_script(mini_project, "prepare", "--dataset", "mini") == 0
    latest = _latest(mini_project)
    config = load_dataset_config(mini_project.config_path, mini_project.root)
    snapshot = load_snapshot(
        mini_project.processed_root / latest["snapshot"],
        mini_project.root,
        expected_fingerprint=latest["fingerprint"],
    )
    assert latest["fingerprint"] == snapshot.fingerprint
    assert len(snapshot.rows) == 24
    assert snapshot.manifest["counts"]["splits"] == {
        "train": 12,
        "val": 6,
        "test": 6,
    }
    assert snapshot.manifest["counts"]["classes"] == {
        "Alpha": 8,
        "Beta": 8,
        "Gamma": 8,
    }
    assert snapshot.manifest["config_fingerprint"] == config.fingerprint
    assert snapshot.manifest["stats"]["mean"]
    assert (snapshot.path / "effective_config.yaml").is_file()
    assert (snapshot.path / "checks_pre_exclusion.json").is_file()


def test_prepare_reads_every_image_once(
    mini_project: MiniProject,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_open = Image.open
    opened: list[object] = []

    def counting_open(*args, **kwargs):
        opened.append(args[0])
        return original_open(*args, **kwargs)

    monkeypatch.setattr(Image, "open", counting_open)
    assert run_script(mini_project, "prepare", "--dataset", "mini") == 0
    assert len(opened) == 24


def test_unknown_class_blocks_and_keeps_minus_one_in_audit_table(
    mini_project: MiniProject,
) -> None:
    make_image(
        mini_project.raw_root / "train" / "Unknown" / "u.png",
        seed=999,
    )
    assert run_script(mini_project, "prepare", "--dataset", "mini") == 1
    assert not (mini_project.processed_root / "latest.json").exists()
    blocked_root = mini_project.processed_root / "blocked"
    blocked_dirs = [path for path in blocked_root.iterdir() if path.is_dir()]
    assert len(blocked_dirs) == 1
    table = blocked_dirs[0] / "table_scanned.csv"
    with table.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    unknown = [row for row in rows if row["path"].startswith("train/Unknown/")]
    assert unknown
    assert unknown[0]["label"] == "-1"
    assert (blocked_dirs[0] / "checks.json").is_file()


def test_explicit_exclusion_resolves_unknown_class(
    mini_project: MiniProject,
) -> None:
    make_image(
        mini_project.raw_root / "train" / "Unknown" / "u.png",
        seed=999,
    )
    write_yaml(
        mini_project.exclude_path,
        {
            "format_version": 1,
            "exclude": [
                {
                    "path": "train/Unknown/u.png",
                    "reason": "类别表之外的目录，课程实验中显式剔除",
                }
            ],
        },
    )
    assert run_script(mini_project, "prepare", "--dataset", "mini") == 0
    latest = _latest(mini_project)
    snapshot = load_snapshot(
        mini_project.processed_root / latest["snapshot"],
        mini_project.root,
    )
    assert len(snapshot.rows) == 24
    assert snapshot.manifest["excluded"] == 1
    assert "train/Unknown/u.png" not in {row["path"] for row in snapshot.rows}


def test_norm_statistics_are_computed_from_train_split_only(
    mini_project: MiniProject,
) -> None:
    from tests.helpers import CLASSES

    for class_index, class_name in enumerate(CLASSES):
        color = 10 + class_index * 50
        for path in (mini_project.raw_root / "train" / class_name).glob("*.png"):
            Image.new("L", (16, 16), color).save(path)
    assert run_script(mini_project, "prepare", "--dataset", "mini") == 0
    latest = _latest(mini_project)
    snapshot = load_snapshot(
        mini_project.processed_root / latest["snapshot"],
        mini_project.root,
    )
    stats = snapshot.manifest["stats"]
    expected = (10 + 60 + 110) / 3 / 255
    assert stats["mean"][0] == pytest.approx(expected, rel=1e-6)
    assert stats["split"] == "train"


def test_fingerprint_changes_after_replacing_one_image(
    mini_project: MiniProject,
) -> None:
    assert run_script(mini_project, "prepare", "--dataset", "mini") == 0
    old = _latest(mini_project)
    old_snapshot = load_snapshot(
        mini_project.processed_root / old["snapshot"],
        mini_project.root,
    )
    make_image(
        mini_project.raw_root / "test" / "Alpha" / "Alpha_0.png",
        seed=1111,
    )
    with pytest.raises(SnapshotError):
        load_snapshot(old_snapshot.path, mini_project.root, verify_data=True)
    assert run_script(mini_project, "prepare", "--dataset", "mini") == 0
    new = _latest(mini_project)
    assert new["fingerprint"] != old["fingerprint"]
    assert new["snapshot"] != old["snapshot"]
    assert snapshot_available(mini_project, old["snapshot"])
    assert snapshot_available(mini_project, new["snapshot"])


def test_prepare_fails_with_clear_config_path(
    mini_project: MiniProject,
) -> None:
    text = mini_project.config_path.read_text(encoding="utf-8")
    mini_project.config_path.write_text(
        text.replace("method: source", "method: sourcee", 1),
        encoding="utf-8",
    )
    assert run_script(mini_project, "prepare", "--dataset", "mini") == 1
    assert not (mini_project.processed_root / "latest.json").exists()


def snapshot_available(project: MiniProject, relative: str) -> bool:
    return (project.processed_root / relative / "manifest.json").is_file()


def test_config_path_helper() -> None:
    path = dataset_config_path(Path("C:/project"), "mini")
    assert path.as_posix().endswith("configs/datasets/mini/dataset.yaml")
