"""Flat images whose class is encoded by a filename prefix."""

from __future__ import annotations

from pathlib import Path

from alzheimer_mri.data.layouts import register_layout
from alzheimer_mri.data.layouts.base import (
    DiscoveredSample,
    LayoutRequest,
    class_for_filename,
    images_under,
    relative_path,
)


class FilenameLayout:
    name = "filename"
    provides_splits = False
    uses_filename_prefixes = True

    def discover(self, root: Path, request: LayoutRequest) -> list[DiscoveredSample]:
        samples: list[DiscoveredSample] = []
        for path in images_under(root, request.extensions):
            class_name, label = class_for_filename(
                path, request.filename_prefixes, request.class_labels
            )
            samples.append(
                DiscoveredSample(
                    path=relative_path(path, root),
                    class_name=class_name,
                    label=label,
                    source_split="",
                )
            )
        return sorted(samples, key=lambda sample: sample.path)


register_layout(FilenameLayout())
