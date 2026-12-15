"""Named, config-assembled tensor augmentations."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from torch import nn
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from alzheimer_mri.common.errors import ConfigError
from alzheimer_mri.common.registry import Registry
from alzheimer_mri.common.schema import ConfigView


class Augmentation:
    name: str
    defaults: Mapping[str, Any] = {}
    bounds: Mapping[str, tuple[float, float]] = {}

    def build(self, params: Mapping[str, Any]) -> nn.Module:
        raise NotImplementedError


class RandomRotation(Augmentation):
    name = "random_rotation"
    defaults = {"degrees": 5.0}
    bounds = {"degrees": (0.0, 180.0)}

    def build(self, params: Mapping[str, Any]) -> nn.Module:
        degrees = float(params["degrees"])
        return transforms.RandomRotation(
            degrees=(-degrees, degrees),
            interpolation=InterpolationMode.BILINEAR,
        )


class RandomAffineTranslation(Augmentation):
    name = "random_affine_translation"
    defaults = {"translate": 0.04}
    bounds = {"translate": (0.0, 0.49)}

    def build(self, params: Mapping[str, Any]) -> nn.Module:
        translate = float(params["translate"])
        return transforms.RandomAffine(
            degrees=0,
            translate=(translate, translate),
            interpolation=InterpolationMode.BILINEAR,
        )


class RandomHorizontalFlip(Augmentation):
    name = "random_horizontal_flip"
    defaults = {"p": 0.5}
    bounds = {"p": (0.0, 1.0)}

    def build(self, params: Mapping[str, Any]) -> nn.Module:
        return transforms.RandomHorizontalFlip(p=float(params["p"]))


AUGMENTATIONS: Registry[Augmentation] = Registry("augmentation")
for augmentation in (
    RandomRotation(),
    RandomAffineTranslation(),
    RandomHorizontalFlip(),
):
    AUGMENTATIONS.register(augmentation.name, augmentation)


@dataclass(frozen=True)
class AugmentationSetting:
    name: str
    enabled: bool
    params: Mapping[str, Any]


def validated_params(
    augmentation: Augmentation,
    params: Mapping[str, Any],
    *,
    source: str,
    field: str,
) -> dict[str, Any]:
    view = ConfigView(params, source=source, path=field)
    view.check_keys(tuple(augmentation.defaults))
    effective = dict(augmentation.defaults)
    for key, default in augmentation.defaults.items():
        if key not in view.data:
            continue
        if isinstance(default, bool):
            effective[key] = view.boolean(key)
        elif isinstance(default, int):
            effective[key] = view.integer(key)
        elif isinstance(default, float):
            effective[key] = view.number(key)
        elif isinstance(default, str):
            effective[key] = view.string(key)
        else:
            effective[key] = view.data[key]
    return effective


def validate_bounds(
    augmentation: Augmentation,
    params: Mapping[str, Any],
    *,
    source: str,
    field: str,
) -> None:
    for key, (lower, upper) in augmentation.bounds.items():
        value = float(params[key])
        if value < lower or value > upper:
            raise ConfigError(
                source,
                field,
                f"{key} 应在 [{lower}, {upper}] 内，实际为 {value}",
            )


def build_train_transform(settings: Sequence[AugmentationSetting]) -> transforms.Compose:
    selected: list[nn.Module] = []
    for setting in settings:
        if not setting.enabled:
            continue
        augmentation = AUGMENTATIONS.get(setting.name)
        selected.append(augmentation.build(setting.params))
    return transforms.Compose(selected)
