from __future__ import annotations

from pathlib import Path

import pytest
import torch
from PIL import Image
from tests.factories import CLASSES, save_toy_package, toy_plan
from tests.helpers import make_image

from alzheimer_mri.common.errors import InputValidationError, ModelPackageError
from alzheimer_mri.common.images import read_image
from alzheimer_mri.model_io.images import load_and_preprocess, read_source_tensor
from alzheimer_mri.model_io.package import load_model_package
from alzheimer_mri.model_io.preprocessing import build_preprocess_plan
from alzheimer_mri.models.loading import build_from_record
from alzheimer_mri.train.augmentations import (
    AugmentationSetting,
    build_train_transform,
)
from alzheimer_mri.train.dataset import LabeledImageDataset


def test_preprocess_plan_repeats_grayscale_stats_for_three_channel_models() -> None:
    plan = build_preprocess_plan(
        model_channels=3,
        source_channels=1,
        source_height=16,
        source_width=16,
        model_height=16,
        model_width=16,
        mean=[0.25],
        std=[0.5],
    )
    assert plan.mean == (0.25, 0.25, 0.25)
    assert plan.std == (0.5, 0.5, 0.5)


def test_preprocessing_rejects_channel_and_size_mismatch(tmp_path: Path) -> None:
    plan = toy_plan()
    gray = tmp_path / "gray.png"
    rgb = tmp_path / "rgb.png"
    small = tmp_path / "small.png"
    make_image(gray, seed=1)
    make_image(rgb, mode="RGB", seed=2)
    make_image(small, size=(8, 8), seed=3)
    tensor = load_and_preprocess(gray, plan)
    assert tuple(tensor.shape) == (1, 16, 16)
    with pytest.raises(InputValidationError, match="通道不符"):
        read_source_tensor(rgb, plan)
    with pytest.raises(InputValidationError, match="尺寸不符"):
        read_source_tensor(small, plan)


def test_sixteen_bit_grayscale_is_scaled_to_unit_interval(tmp_path: Path) -> None:
    path = tmp_path / "16bit.png"
    Image.new("I;16", (4, 4), 65535).save(path)
    decoded = read_image(path)
    assert decoded.channels == 1
    assert float(decoded.array.max()) == pytest.approx(1.0)
    assert float(decoded.array.min()) == pytest.approx(1.0)


def test_training_dataset_and_inference_share_one_preprocessing_path(
    tmp_path: Path,
) -> None:
    plan = toy_plan()
    path = tmp_path / "sample.png"
    make_image(path, seed=5)
    rows = [{"path": "sample.png", "label": 1}]
    dataset = LabeledImageDataset(rows, root=tmp_path, plan=plan, augment=None)
    dataset_tensor, label = dataset[0]
    inference_tensor = load_and_preprocess(path, plan)
    assert torch.equal(dataset_tensor, inference_tensor)
    assert label == 1


def test_disabled_augmentation_is_not_in_the_transform_chain() -> None:
    transform = build_train_transform(
        [
            AugmentationSetting("random_rotation", True, {"degrees": 3.0}),
            AugmentationSetting("random_horizontal_flip", False, {"p": 0.5}),
        ]
    )
    names = [type(item).__name__ for item in transform.transforms]
    assert names == ["RandomRotation"]


def test_model_package_round_trip_is_self_contained(tmp_path: Path) -> None:
    path = save_toy_package(tmp_path)
    package = load_model_package(path, device="cpu")
    model = build_from_record(
        {
            "name": "small_cnn",
            "module": "alzheimer_mri.models.zoo.small_cnn",
            "params": {"conv_channels": [4, 8], "dropout": 0.1},
            "input_channels": 1,
        },
        num_classes=len(CLASSES),
    )
    model.load_state_dict(package.payload["state_dict"])
    model.eval()
    sample = torch.zeros(1, 1, 16, 16)
    with torch.inference_mode():
        assert torch.allclose(model(sample), package.model(sample))


def test_model_package_rejects_snapshot_mismatch(tmp_path: Path) -> None:
    path = save_toy_package(tmp_path)
    with pytest.raises(ModelPackageError, match="数据快照不匹配"):
        load_model_package(path, expected_snapshot="c" * 64)


def test_model_package_rejects_unknown_format_version(tmp_path: Path) -> None:
    path = save_toy_package(tmp_path)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    payload["format_version"] = 99
    torch.save(payload, path)
    with pytest.raises(ModelPackageError, match="格式版本"):
        load_model_package(path)


def test_three_channel_model_can_repeat_one_grayscale_source_channel(
    tmp_path: Path,
) -> None:
    path = tmp_path / "gray.png"
    make_image(path, seed=8)
    plan = build_preprocess_plan(
        model_channels=3,
        source_channels=1,
        source_height=16,
        source_width=16,
        model_height=16,
        model_width=16,
        mean=[0.5],
        std=[0.2],
    )
    tensor = load_and_preprocess(path, plan)
    assert tuple(tensor.shape) == (3, 16, 16)
