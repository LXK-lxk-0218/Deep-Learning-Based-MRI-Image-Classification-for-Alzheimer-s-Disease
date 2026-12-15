"""Class folders directly under a dataset root."""

from __future__ import annotations

from pathlib import Path

from alzheimer_mri.data.layouts import register_layout
from alzheimer_mri.data.layouts.base import (
    DiscoveredSample,
    LayoutRequest,
    class_directories,
    class_for_folder,
    direct_images,
    images_under,
    relative_path,
    unclassified_sample,
)


class FolderLayout:
    name = "folder"
    provides_splits = False
    uses_filename_prefixes = False

    def discover(self, root: Path, request: LayoutRequest) -> list[DiscoveredSample]:
        samples: list[DiscoveredSample] = []
        for child in class_directories(root):
            class_name, label = class_for_folder(child.name, request.class_labels)
            for path in images_under(child, request.extensions):
                samples.append(
                    DiscoveredSample(
                        path=relative_path(path, root),
                        class_name=class_name,
                        label=label,
                        source_split="",
                    )
                )
        for path in direct_images(root, request.extensions):
            samples.append(unclassified_sample(path, root, ""))
        return sorted(samples, key=lambda sample: sample.path)


register_layout(FolderLayout())
