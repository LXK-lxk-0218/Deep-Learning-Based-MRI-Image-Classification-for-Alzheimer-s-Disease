"""Execute registered checks over one pre-scanned, read-only metadata table."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from alzheimer_mri.common.errors import DataError
from alzheimer_mri.common.timing import Timer
from alzheimer_mri.data.checks import CHECKS
from alzheimer_mri.data.checks.base import CheckSettings, Finding


def run_checks(
    rows: Sequence[Mapping[str, Any]],
    settings: Sequence[CheckSettings],
    context: Mapping[str, Any],
) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    for setting in settings:
        if not setting.enabled:
            continue
        if setting.name not in CHECKS:
            raise DataError(f"未知检查项：{setting.name}")
        check = CHECKS.get(setting.name)
        missing_fields = [name for name in check.fields if rows and name not in rows[0]]
        if missing_fields:
            raise DataError(
                f"检查项 {check.name} 需要字段 {', '.join(missing_fields)}，但扫描表未提供"
            )
        projected = [{field: row.get(field) for field in check.fields} for row in rows]
        timer = Timer(check.name)
        with timer:
            findings = check.run(projected, dict(setting.params), context)
        results.append(
            {
                "name": check.name,
                "status": _status(findings),
                "elapsed_seconds": round(timer.elapsed_seconds, 6),
                "findings": [
                    {
                        "level": finding.level,
                        "code": finding.code,
                        "message": finding.message,
                        "sample_paths": list(finding.sample_paths),
                    }
                    for finding in findings
                ],
            }
        )
    errors = sum(
        1 for result in results for finding in result["findings"] if finding["level"] == "error"
    )
    warnings = sum(
        1 for result in results for finding in result["findings"] if finding["level"] == "warning"
    )
    return {
        "format_version": 1,
        "summary": {
            "checks": len(results),
            "errors": errors,
            "warnings": warnings,
        },
        "checks": results,
    }


def _status(findings: Sequence[Finding]) -> str:
    if any(finding.level == "error" for finding in findings):
        return "error"
    if any(finding.level == "warning" for finding in findings):
        return "warning"
    return "pass"
