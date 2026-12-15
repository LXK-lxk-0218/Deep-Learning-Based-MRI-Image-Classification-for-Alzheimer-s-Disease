from __future__ import annotations

from pathlib import Path

from alzheimer_mri.model_io.package import save_model_package
from alzheimer_mri.model_io.preprocessing import build_preprocess_plan
from alzheimer_mri.models.loading import build_from_record

CLASSES = (
    {"name": "One", "label": 0},
    {"name": "Two", "label": 1},
    {"name": "Three", "label": 2},
)


def toy_plan():
    return build_preprocess_plan(
        model_channels=1,
        source_channels=1,
        source_height=16,
        source_width=16,
        model_height=16,
        model_width=16,
        mean=[0.5],
        std=[0.25],
    )


def save_toy_package(root: Path) -> Path:
    plan = toy_plan()
    record = {
        "name": "small_cnn",
        "module": "alzheimer_mri.models.zoo.small_cnn",
        "params": {"conv_channels": [4, 8], "dropout": 0.1},
        "input_channels": 1,
    }
    model = build_from_record(record, num_classes=len(CLASSES))
    path = root / "toy_model.pt"
    save_model_package(
        path,
        model_record=record,
        state_dict=model.state_dict(),
        plan=plan,
        classes=list(CLASSES),
        snapshot_fingerprint="a" * 64,
        dataset="mini",
        config_fingerprint="b" * 64,
        code_version={"commit": None, "dirty": None},
        train_config={"format_version": 1},
        training_summary={"best_epoch": 1},
    )
    return path
