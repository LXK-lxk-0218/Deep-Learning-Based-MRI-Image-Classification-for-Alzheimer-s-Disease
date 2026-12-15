"""Check registry. Each check is one sub-package and auto-registers."""

from __future__ import annotations

import importlib
import pkgutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from alzheimer_mri.common.registry import Registry
from alzheimer_mri.data.checks.base import (
    Check,
    CheckSettings,
    Finding,
    validated_params,
)

CHECKS: Registry[Check] = Registry("check")
_discovered = False


def register_check(check: Check) -> Check:
    return CHECKS.register(check.name, check)


def discover_checks() -> None:
    global _discovered
    if _discovered:
        return
    for module_info in pkgutil.iter_modules([str(Path(__file__).parent)]):
        if not module_info.ispkg:
            continue
        importlib.import_module(f"{__name__}.{module_info.name}")
    _discovered = True


discover_checks()


def run_checks(
    rows: Sequence[Mapping[str, Any]],
    settings: Sequence[CheckSettings],
    context: Mapping[str, Any],
) -> dict[str, Any]:
    from alzheimer_mri.data.checks.runner import run_checks as execute

    return execute(rows, settings, context)


def render_checks_markdown(report: dict[str, Any], *, dataset: str) -> str:
    from alzheimer_mri.data.checks.report import render_checks_markdown as render

    return render(report, dataset=dataset)


__all__ = [
    "CHECKS",
    "Check",
    "CheckSettings",
    "Finding",
    "discover_checks",
    "register_check",
    "render_checks_markdown",
    "run_checks",
    "validated_params",
]
