from __future__ import annotations

from pathlib import Path

import pytest

from alzheimer_mri.common.run import run_session
from alzheimer_mri.common.yaml_io import load_yaml_mapping


def test_runs_are_unique_and_successful(tmp_path: Path) -> None:
    with run_session(tmp_path, stage="test", dataset="d", model="m") as first:
        pass
    with run_session(tmp_path, stage="test", dataset="d", model="m") as second:
        pass
    assert first.path != second.path
    assert (first.path / "run.yaml").is_file()
    record = load_yaml_mapping(first.yaml_path())
    assert record["status"] == "success"
    assert record["exit_code"] == 0
    assert record["elapsed_seconds"] >= 0


def test_uncaught_exception_is_recorded_in_run_yaml_and_log(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="boom"):
        with run_session(tmp_path, stage="test", dataset="d", model="bad") as session:
            raise RuntimeError("boom")
    record = load_yaml_mapping(session.yaml_path())
    assert record["status"] == "failed"
    assert record["exit_code"] == 1
    assert "RuntimeError: boom" in record["error"]
    log = (session.path / "run.log").read_text(encoding="utf-8")
    assert "Traceback" in log
    assert "RuntimeError: boom" in log
