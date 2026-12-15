from __future__ import annotations

import csv
from pathlib import Path

import pytest
from tests.factories import save_toy_package
from tests.helpers import make_image

from alzheimer_mri.common.errors import CommandError
from alzheimer_mri.infer.predictor import predict
from alzheimer_mri.model_io.package import load_model_package


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_folder_prediction_records_every_bad_input(tmp_path: Path) -> None:
    package = load_model_package(save_toy_package(tmp_path), device="cpu")
    source = tmp_path / "source"
    make_image(source / "good.png", seed=1)
    (source / "broken.jpg").write_bytes(b"not an image")
    make_image(source / "rgb.png", mode="RGB", seed=2)
    make_image(source / "small.png", size=(8, 8), seed=3)
    output = tmp_path / "predictions.csv"
    result = predict(
        package,
        source=source,
        output_path=output,
        project_root=tmp_path,
        batch_size=2,
    )
    assert result.total == 4
    assert result.valid == 1
    assert result.errors == 3
    rows = {row["path"]: row for row in _rows(output)}
    assert rows["good.png"]["status"] == "ok"
    assert rows["good.png"]["predicted_class"] in {"One", "Two", "Three"}
    assert rows["broken.jpg"]["status"] == "error"
    assert "无法解码" in rows["broken.jpg"]["error"]
    assert rows["rgb.png"]["status"] == "error"
    assert "通道不符" in rows["rgb.png"]["error"]
    assert rows["small.png"]["status"] == "error"
    assert "尺寸不符" in rows["small.png"]["error"]


def test_empty_or_non_image_source_is_an_error(tmp_path: Path) -> None:
    package = load_model_package(save_toy_package(tmp_path), device="cpu")
    source = tmp_path / "empty"
    source.mkdir()
    (source / "notes.txt").write_text("not an image", encoding="utf-8")
    with pytest.raises(CommandError, match="不含支持的图像"):
        predict(
            package,
            source=source,
            output_path=tmp_path / "predictions.csv",
            project_root=tmp_path,
        )


def test_single_image_prediction(tmp_path: Path) -> None:
    package = load_model_package(save_toy_package(tmp_path), device="cpu")
    source = tmp_path / "single.png"
    make_image(source, seed=4)
    output = tmp_path / "predictions.csv"
    result = predict(
        package,
        source=source,
        output_path=output,
        project_root=tmp_path,
    )
    assert result.valid == 1
    rows = _rows(output)
    assert rows[0]["path"] == "single.png"
    assert rows[0]["status"] == "ok"


def test_all_bad_inputs_still_produce_error_rows(tmp_path: Path) -> None:
    package = load_model_package(save_toy_package(tmp_path), device="cpu")
    source = tmp_path / "bad.png"
    source.write_bytes(b"broken")
    output = tmp_path / "predictions.csv"
    result = predict(
        package,
        source=source,
        output_path=output,
        project_root=tmp_path,
    )
    assert result.valid == 0
    assert result.errors == 1
    rows = _rows(output)
    assert rows[0]["status"] == "error"
