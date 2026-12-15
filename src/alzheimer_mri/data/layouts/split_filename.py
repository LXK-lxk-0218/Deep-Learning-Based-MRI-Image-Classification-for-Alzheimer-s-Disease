"""Dataset-provided splits whose class is encoded by a filename prefix."""

from __future__ import annotations

from pathlib import Path

from alzheimer_mri.data.layouts import register_layout
from alzheimer_mri.data.layouts.base import (
    DiscoveredSample,
    LayoutRequest,
    class_for_filename,
    images_under,
    is_image_file,
    relative_path,
    unclassified_sample,
)


class SplitFilenameLayout:
    name = "split_filename"
    provides_splits = True
    uses_filename_prefixes = True

    def discover(self, root: Path, request: LayoutRequest) -> list[DiscoveredSample]:
        samples: list[DiscoveredSample] = []
        handled: set[Path] = set()
        for split_name, directory_name in request.split_dirs.items():
            split_root = root / directory_name
            if not split_root.is_dir():
                continue
            for path in images_under(split_root, request.extensions):
                class_name, label = class_for_filename(
                    path, request.filename_prefixes, request.class_labels
                )
                samples.append(
                    DiscoveredSample(
                        path=relative_path(path, root),
                        class_name=class_name,
                        label=label,
                        source_split=split_name,
                    )
                )
                handled.add(path.resolve())
        for path in sorted(root.rglob("*")):
            if not is_image_file(path, request.extensions):
                continue
            if path.resolve() in handled:
                continue
            samples.append(unclassified_sample(path, root, ""))
        return sorted(samples, key=lambda sample: sample.path)


register_layout(SplitFilenameLayout())
