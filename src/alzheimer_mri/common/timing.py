"""The project's single timing mechanism."""

from __future__ import annotations

import time


class Timer:
    """Measure a named operation and expose the elapsed seconds."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.elapsed_seconds = 0.0
        self._start = 0.0

    def __enter__(self) -> Timer:
        self._start = time.perf_counter()
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> bool:
        self.elapsed_seconds = time.perf_counter() - self._start
        return False

    def as_dict(self) -> dict[str, float | str]:
        return {"name": self.name, "elapsed_seconds": round(self.elapsed_seconds, 6)}
