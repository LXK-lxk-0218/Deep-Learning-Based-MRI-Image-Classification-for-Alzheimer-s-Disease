"""Name-to-builder registration. Builders are imported only when requested."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from alzheimer_mri.common.registry import Registry

ModelBuilder = Callable[..., Any]
MODEL_BUILDERS: Registry[ModelBuilder] = Registry("model")


def register_model(name: str) -> Callable[[ModelBuilder], ModelBuilder]:
    def decorator(builder: ModelBuilder) -> ModelBuilder:
        MODEL_BUILDERS.register(name, builder)
        return builder

    return decorator
