"""Unique run directories, run.yaml records, and exception logging."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any

from alzheimer_mri.common.gitinfo import git_info
from alzheimer_mri.common.logging import setup_logging
from alzheimer_mri.common.paths import utc_now_iso, utc_stamp
from alzheimer_mri.common.timing import Timer
from alzheimer_mri.common.yaml_io import write_yaml_file

_invocation: ContextVar[list[str]] = ContextVar("alzheimer_mri_invocation", default=[])
_logger = logging.getLogger(__name__)


def set_invocation(argv: list[str]) -> None:
    _invocation.set(list(argv))


def current_invocation() -> list[str]:
    return list(_invocation.get())


class RunSession:
    def __init__(
        self,
        path: Path,
        *,
        stage: str,
        dataset: str,
        model: str | None,
        config_fingerprint: str | None,
        git: dict[str, Any],
        started_at: str,
    ) -> None:
        self.path = path
        self.record: dict[str, Any] = {
            "format_version": 1,
            "stage": stage,
            "dataset": dataset,
            "model": model,
            "command": current_invocation(),
            "started_at": started_at,
            "finished_at": None,
            "status": "running",
            "exit_code": None,
            "elapsed_seconds": None,
            "config_fingerprint": config_fingerprint,
            "snapshot_fingerprint": None,
            "git": git,
        }
        write_yaml_file(self.path / "run.yaml", self.record)

    def add(self, **fields: Any) -> None:
        self.record.update(fields)
        write_yaml_file(self.path / "run.yaml", self.record)

    def yaml_path(self) -> Path:
        return self.path / "run.yaml"


def _unique_run_dir(parent: Path, stem: str) -> Path:
    candidate = parent / stem
    if not candidate.exists():
        return candidate
    index = 2
    while True:
        candidate = parent / f"{stem}-{index}"
        if not candidate.exists():
            return candidate
        index += 1


@contextmanager
def run_session(
    project_root: Path,
    *,
    stage: str,
    dataset: str,
    model: str | None = None,
    config_fingerprint: str | None = None,
) -> Iterator[RunSession]:
    """Create an isolated run directory and always finalize run.yaml."""

    stamp = utc_stamp()
    label = model or stage
    parent = project_root / "runs" / stage / dataset
    parent.mkdir(parents=True, exist_ok=True)
    path = _unique_run_dir(parent, f"{stamp}-{label}")
    path.mkdir(parents=True)
    setup_logging(path)
    started_at = utc_now_iso()
    session = RunSession(
        path,
        stage=stage,
        dataset=dataset,
        model=model,
        config_fingerprint=config_fingerprint,
        git=git_info(project_root),
        started_at=started_at,
    )
    timer = Timer("run")
    try:
        with timer:
            yield session
    except BaseException as exc:
        _logger.exception("运行失败：%s", exc)
        session.add(
            status="failed",
            exit_code=1,
            finished_at=utc_now_iso(),
            elapsed_seconds=round(timer.elapsed_seconds, 6),
            error=f"{type(exc).__name__}: {exc}",
        )
        raise
    else:
        session.add(
            status="success",
            exit_code=0,
            finished_at=utc_now_iso(),
            elapsed_seconds=round(timer.elapsed_seconds, 6),
        )
