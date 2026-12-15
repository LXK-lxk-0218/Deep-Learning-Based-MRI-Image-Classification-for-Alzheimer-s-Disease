"""Render a checks report to Markdown without re-reading any data."""

from __future__ import annotations

from typing import Any


def render_checks_markdown(report: dict[str, Any], *, dataset: str) -> str:
    summary = report["summary"]
    lines = [
        f"# 数据检查报告：{dataset}",
        "",
        f"- 检查项：{summary['checks']}",
        f"- error 级发现：{summary['errors']}",
        f"- warning 级发现：{summary['warnings']}",
        "",
        "| 检查项 | 状态 | 耗时（秒） | 发现数 |",
        "|---|---|---:|---:|",
    ]
    for check in report["checks"]:
        lines.append(
            f"| `{check['name']}` | {check['status']} | "
            f"{check['elapsed_seconds']:.6f} | {len(check['findings'])} |"
        )
    for check in report["checks"]:
        if not check["findings"]:
            continue
        lines.extend(["", f"## `{check['name']}`", ""])
        for finding in check["findings"]:
            lines.append(f"- **{finding['level']}** / `{finding['code']}`：{finding['message']}")
            if finding["sample_paths"]:
                lines.append(
                    "  - 涉及样本（前 20 条）："
                    + ", ".join(f"`{path}`" for path in finding["sample_paths"][:20])
                )
    lines.append("")
    return "\n".join(lines)
