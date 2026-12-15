"""Project-wide, user-facing error types."""

from __future__ import annotations


class ProjectError(Exception):
    """Base class for errors that should be reported without a traceback."""


class ConfigError(ProjectError):
    """An invalid configuration value at a specific file and field."""

    def __init__(self, source: str, field: str, reason: str) -> None:
        self.source = source
        self.field = field
        self.reason = reason
        location = f"{source} › {field}" if field else source
        super().__init__(f"{location}: {reason}")


class DataError(ProjectError):
    """Invalid or inconsistent data."""


class SnapshotError(DataError):
    """A snapshot cannot be resolved or fails integrity verification."""


class DataValidationError(DataError):
    """Checks found unresolved blocking errors; no usable snapshot was written."""


class ModelError(ProjectError):
    """A model is unknown, disabled, or cannot be constructed."""


class ModelPackageError(ProjectError):
    """A model package is missing, unsupported, or fails validation."""


class InputValidationError(ProjectError):
    """An inference input is invalid."""


class CommandError(ProjectError):
    """A command cannot run because its arguments or environment are invalid."""
