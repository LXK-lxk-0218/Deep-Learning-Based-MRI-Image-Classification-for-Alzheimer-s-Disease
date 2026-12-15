"""Canonical image decoding rules shared by scanning, training, and inference."""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class DecodedImage:
    array: np.ndarray  # float32, shape (channels, height, width), range [0, 1]
    width: int
    height: int
    channels: int
    mode: str


class ImageDecodeError(ValueError):
    pass


def _array_from_image(image: Image.Image) -> np.ndarray:
    mode = image.mode
    if mode == "L":
        return np.asarray(image, dtype=np.float32)[None, :, :] / 255.0
    if mode == "1":
        return np.asarray(image.convert("L"), dtype=np.float32)[None, :, :] / 255.0
    if mode in {"I;16", "I;16B", "I;16L"}:
        return np.asarray(image, dtype=np.float32)[None, :, :] / 65535.0
    if mode == "RGB":
        array = np.asarray(image, dtype=np.float32) / 255.0
        return np.moveaxis(array, -1, 0)
    raise ImageDecodeError(f"不支持的图像模式 {mode!r}；允许 L、1、I;16、I;16B、I;16L、RGB")


def decode_bytes(data: bytes) -> DecodedImage:
    try:
        with Image.open(io.BytesIO(data)) as image:
            image.load()
            width, height = image.size
            mode = image.mode
            array = _array_from_image(image)
    except ImageDecodeError:
        raise
    except Exception as exc:
        raise ImageDecodeError(f"{type(exc).__name__}: {exc}") from exc
    if array.ndim != 3 or array.shape[1:] != (height, width):
        raise ImageDecodeError("解码后的数组形状与图像尺寸不一致")
    return DecodedImage(
        array=np.ascontiguousarray(array, dtype=np.float32),
        width=width,
        height=height,
        channels=int(array.shape[0]),
        mode=mode,
    )


def read_image(path: Path) -> DecodedImage:
    try:
        data = Path(path).read_bytes()
    except OSError as exc:
        raise ImageDecodeError(f"无法读取文件：{exc}") from exc
    return decode_bytes(data)


def pixel_moments(decoded: DecodedImage) -> tuple[list[float], list[float], int]:
    """Return per-channel sums and sums of squares without reading the file again."""

    sums = [float(value) for value in decoded.array.sum(axis=(1, 2))]
    sumsq = [float(value) for value in np.square(decoded.array).sum(axis=(1, 2))]
    return sums, sumsq, decoded.width * decoded.height
