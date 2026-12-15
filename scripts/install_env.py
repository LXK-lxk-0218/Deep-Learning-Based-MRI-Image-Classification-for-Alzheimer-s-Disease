"""One-command install into the local Python 3.13.5 (no uv, no virtualenv)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = (3, 13, 5)


def main() -> int:
    if sys.version_info[:3] != EXPECTED:
        print(
            f"需要 Python 3.13.5，当前为 {sys.version_info.major}."
            f"{sys.version_info.minor}.{sys.version_info.micro}"
        )
        return 1
    steps = [
        (
            [sys.executable, "-m", "pip", "install", "-r", "requirements.lock"],
            "install locked dependencies",
        ),
        (
            [sys.executable, "-m", "pip", "install", "-e", ".", "--no-deps"],
            "install this project in editable mode",
        ),
    ]
    for command, label in steps:
        print(f"== {label} ==", flush=True)
        completed = subprocess.run(command, cwd=ROOT, check=False)
        if completed.returncode != 0:
            print(f"FAILED: {label} (exit {completed.returncode})", flush=True)
            return completed.returncode
    print("INSTALL COMPLETE: mri-cls --version", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
