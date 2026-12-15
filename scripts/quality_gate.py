"""Run the single quality gate: lint, format check, and tests."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(label: str, command: list[str]) -> int:
    print(f"== {label} ==", flush=True)
    completed = subprocess.run(command, cwd=ROOT, check=False)
    if completed.returncode != 0:
        print(f"FAILED: {label} (exit {completed.returncode})", flush=True)
    return completed.returncode


def main() -> int:
    commands = [
        ("lint", [sys.executable, "-m", "ruff", "check", "."]),
        (
            "format",
            [sys.executable, "-m", "ruff", "format", "--check", "."],
        ),
        ("tests", [sys.executable, "-m", "pytest"]),
    ]
    for label, command in commands:
        code = run(label, command)
        if code != 0:
            return code
    print("QUALITY GATE: ALL GREEN", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
