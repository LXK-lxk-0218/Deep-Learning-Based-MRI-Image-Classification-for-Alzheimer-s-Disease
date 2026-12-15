from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

CLASSES = ("Alpha", "Beta", "Gamma")


@dataclass(frozen=True)
class MiniProject:
    root: Path
    dataset: str
    raw_root: Path
    processed_root: Path
    config_path: Path
    exclude_path: Path
    models_path: Path
    train_config_path: Path

    @property
    def class_names(self) -> tuple[str, ...]:
        return CLASSES


def make_image(
    path: Path,
    *,
    size: tuple[int, int] = (16, 16),
    mode: str = "L",
    seed: int = 0,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    width, height = size
    base = np.arange(width * height, dtype=np.int64).reshape(height, width)
    if mode == "L":
        array = ((base * 3 + seed * 17) % 256).astype(np.uint8)
        image = Image.fromarray(array)
    elif mode == "RGB":
        arrays = [((base * (index + 2) + seed * 11) % 256).astype(np.uint8) for index in range(3)]
        image = Image.fromarray(np.stack(arrays, axis=-1))
    elif mode == "I;16":
        array16 = ((base * 257 + seed * 997) % 65536).astype(np.uint16)
        image = Image.fromarray(array16)
    else:
        raise ValueError(f"unsupported test image mode: {mode}")
    image.save(path)


def write_yaml(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(
            data,
            allow_unicode=True,
            sort_keys=False,
            default_flow_style=False,
        ),
        encoding="utf-8",
    )


def _dataset_config(project: MiniProject, n_train: int, n_val: int, n_test: int) -> dict:
    del n_train, n_val, n_test
    return {
        "format_version": 1,
        "name": project.dataset,
        "description": "tiny synthetic 3-class MRI-like dataset for tests",
        "root": "data/raw/mini",
        "processed_root": "data/processed",
        "layout": {
            "type": "split_folder",
            "split_dirs": {"train": "train", "val": "val", "test": "test"},
        },
        "classes": [{"name": name, "label": label} for label, name in enumerate(CLASSES)],
        "image": {
            "extensions": [".png", ".jpg"],
            "channels": 1,
            "height": 16,
            "width": 16,
        },
        "split": {
            "method": "source",
            "seed": 7,
            "ratios": {"train": 0.70, "val": 0.15, "test": 0.15},
        },
        "checks": {
            "readable": {"enabled": True},
            "known_class": {"enabled": True},
            "duplicate": {"enabled": True},
            "class_balance": {
                "enabled": True,
                "params": {"max_imbalance_ratio": 5.0, "min_per_class": 1},
            },
            "split_coverage": {"enabled": True},
            "image_spec": {"enabled": True},
        },
        "exclude": "exclude.yaml",
        "provenance": {
            "source_url": "https://example.invalid/test-dataset",
            "license": "CC0-1.0 test fixture",
            "archive_sha256": "0" * 64,
            "note": "synthetic fixture; no real images",
        },
    }


def _train_config() -> dict:
    return {
        "format_version": 1,
        "model": "small_cnn",
        "seed": 7,
        "input": {"height": 16, "width": 16},
        "data": {
            "batch_size": 4,
            "num_workers": 0,
            "augmentation": {
                "random_rotation": {
                    "enabled": True,
                    "params": {"degrees": 3.0},
                },
                "random_horizontal_flip": {
                    "enabled": False,
                    "params": {"p": 0.5},
                },
            },
        },
        "optimizer": {
            "name": "adamw",
            "lr": 0.001,
            "weight_decay": 0.0001,
        },
        "scheduler": {"name": "cosine", "t_max": 2},
        "epochs": 2,
        "early_stopping": {
            "enabled": True,
            "patience": 2,
            "min_delta": 0.0001,
            "monitor": "val_loss",
        },
        "loss": {"class_weight": "balanced"},
        "device": "cpu",
    }


def _models_config(train_config_path: str) -> dict:
    return {
        "format_version": 1,
        "models": {
            "small_cnn": {
                "enabled": True,
                "module": "alzheimer_mri.models.zoo.small_cnn",
                "weights": None,
                "params": {"conv_channels": [4, 8], "dropout": 0.1},
                "input": {"channels": 1, "normalization": "dataset_zscore"},
                "recommended_train_config": train_config_path,
            }
        },
    }


def create_mini_project(
    root: Path,
    *,
    n_train: int = 4,
    n_val: int = 2,
    n_test: int = 2,
    layout: str = "split_folder",
) -> MiniProject:
    root = Path(root)
    dataset = "mini"
    raw_root = root / "data" / "raw" / "mini"
    processed_root = root / "data" / "processed"
    config_path = root / "configs" / "datasets" / dataset / "dataset.yaml"
    exclude_path = config_path.parent / "exclude.yaml"
    models_path = root / "configs" / "models.yaml"
    train_config_path = root / "configs" / "train" / "mini.yaml"
    project = MiniProject(
        root=root,
        dataset=dataset,
        raw_root=raw_root,
        processed_root=processed_root,
        config_path=config_path,
        exclude_path=exclude_path,
        models_path=models_path,
        train_config_path=train_config_path,
    )
    (root / "pyproject.toml").write_text(
        "[project]\nname = 'mini-fixture'\nversion = '0.0.0'\n",
        encoding="utf-8",
    )
    if layout == "split_folder":
        for split_index, (split, count) in enumerate(
            (("train", n_train), ("val", n_val), ("test", n_test))
        ):
            for class_index, class_name in enumerate(CLASSES):
                for index in range(count):
                    make_image(
                        raw_root / split / class_name / f"{class_name}_{index}.png",
                        seed=index + split_index * 100 + class_index * 1000,
                    )
    else:
        raise ValueError(f"unsupported fixture layout: {layout}")
    write_yaml(config_path, _dataset_config(project, n_train, n_val, n_test))
    write_yaml(exclude_path, {"format_version": 1, "exclude": []})
    write_yaml(train_config_path, _train_config())
    write_yaml(models_path, _models_config("configs/train/mini.yaml"))
    return project


def run_script(project: MiniProject, *arguments: str) -> int:
    from alzheimer_mri.cli import main

    return main(["--project-root", str(project.root), *arguments])
