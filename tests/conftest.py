from __future__ import annotations

from pathlib import Path

import pytest

from tests.helpers import MiniProject, create_mini_project


@pytest.fixture
def mini_project(tmp_path: Path) -> MiniProject:
    return create_mini_project(tmp_path)
