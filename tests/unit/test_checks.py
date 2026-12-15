from __future__ import annotations

from pathlib import Path

from PIL import Image
from tests.helpers import make_image

from alzheimer_mri.data.checks import CHECKS
from alzheimer_mri.data.checks.base import CheckSettings
from alzheimer_mri.data.checks.runner import run_checks
from alzheimer_mri.data.layouts.base import DiscoveredSample
from alzheimer_mri.data.snapshot.scan import scan_files


def test_unknown_class_check_keeps_label_minus_one() -> None:
    check = CHECKS.get("known_class")
    findings = check.run(
        [{"path": "u.png", "class_name": "Unknown", "label": -1}],
        {},
        {},
    )
    assert findings[0].level == "error"
    assert findings[0].sample_paths == ("u.png",)


def test_duplicate_check_distinguishes_conflict_from_warning() -> None:
    check = CHECKS.get("duplicate")
    rows = [
        {"path": "a.png", "sha256": "abc", "label": 0, "class_name": "A"},
        {"path": "b.png", "sha256": "abc", "label": 1, "class_name": "B"},
        {"path": "c.png", "sha256": "def", "label": 0, "class_name": "A"},
        {"path": "d.png", "sha256": "def", "label": 0, "class_name": "A"},
    ]
    findings = check.run(rows, {}, {})
    levels = {finding.code: finding.level for finding in findings}
    assert levels == {
        "duplicate_label_conflict": "error",
        "duplicate_content": "warning",
    }


def test_image_spec_check_uses_context_spec() -> None:
    check = CHECKS.get("image_spec")
    rows = [
        {
            "path": "a.png",
            "width": 16,
            "height": 16,
            "channels": 1,
            "decode_ok": True,
        },
        {
            "path": "b.png",
            "width": 8,
            "height": 16,
            "channels": 1,
            "decode_ok": True,
        },
    ]
    findings = check.run(rows, {}, {"image": {"width": 16, "height": 16, "channels": 1}})
    assert findings[0].level == "error"
    assert findings[0].sample_paths == ("b.png",)


def test_checks_do_not_read_images_after_one_pass_scan(
    tmp_path: Path,
    monkeypatch,
) -> None:
    root = tmp_path / "raw"
    samples = []
    for index in range(4):
        relative = f"class{index}/image{index}.png"
        make_image(root / relative, seed=index)
        samples.append(
            DiscoveredSample(
                path=relative,
                class_name=f"class{index}",
                label=index,
                source_split="train",
            )
        )
    original_open = Image.open
    opened: list[object] = []

    def counting_open(*args, **kwargs):
        opened.append(args[0])
        return original_open(*args, **kwargs)

    monkeypatch.setattr(Image, "open", counting_open)
    rows = scan_files(samples, root)
    for row in rows:
        row["split"] = "train"
    assert len(opened) == 4

    def forbidden_open(*args, **kwargs):
        raise AssertionError("检查阶段不应再次打开图像")

    monkeypatch.setattr(Image, "open", forbidden_open)
    report = run_checks(
        rows,
        [
            CheckSettings("readable", True, {}),
            CheckSettings("known_class", True, {}),
            CheckSettings("duplicate", True, {}),
            CheckSettings("class_balance", True, {"max_imbalance_ratio": 5.0, "min_per_class": 1}),
            CheckSettings(
                "split_coverage",
                True,
                {},
            ),
            CheckSettings("image_spec", True, {}),
        ],
        {
            "class_names": ["class0", "class1", "class2", "class3"],
            "split_names": ["train", "val", "test"],
            "image": {"width": 16, "height": 16, "channels": 1},
        },
    )
    assert report["summary"]["checks"] == 6
