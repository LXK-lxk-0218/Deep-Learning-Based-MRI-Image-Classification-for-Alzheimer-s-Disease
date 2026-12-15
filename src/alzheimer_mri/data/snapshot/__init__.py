"""Content-addressed dataset snapshots: public interface."""

from __future__ import annotations

from alzheimer_mri.data.snapshot.csv_io import write_files, write_table
from alzheimer_mri.data.snapshot.fingerprint import (
    FINGERPRINT_ALGORITHM,
    snapshot_fingerprint,
)
from alzheimer_mri.data.snapshot.io import (
    Snapshot,
    load_snapshot,
    resolve_snapshot,
    resolve_snapshot_argument,
    verify_snapshot,
)
from alzheimer_mri.data.snapshot.scan import scan_files

__all__ = [
    "FINGERPRINT_ALGORITHM",
    "Snapshot",
    "load_snapshot",
    "resolve_snapshot",
    "resolve_snapshot_argument",
    "scan_files",
    "snapshot_fingerprint",
    "verify_snapshot",
    "write_files",
    "write_table",
]
