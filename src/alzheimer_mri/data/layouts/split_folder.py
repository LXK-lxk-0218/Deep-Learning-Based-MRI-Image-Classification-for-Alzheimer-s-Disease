"""Dataset-provided train/val/test folders containing class folders."""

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
    is_image_file,
    relative_path,
    unclassified_sample,
)


class SplitFolderLayout:
    name = "split_folder"
    provides_splits = True
    uses_filename_prefixes = False

    def discover(self, root: Path, request: LayoutRequest) -> list[DiscoveredSample]:
        samples: list[DiscoveredSample] = []
        handled: set[Path] = set()
        for split_name, directory_name in request.split_dirs.items():
            split_root = root / directory_name
            if not split_root.is_dir():
                continue
            for child in class_directories(split_root):
                class_name, label = class_for_folder(child.name, request.class_labels)
                for path in images_under(child, request.extensions):
                    samples.append(
                        DiscoveredSample(
                            path=relative_path(path, root),
                            class_name=class_name,
                            label=label,
                            source_split=split_name,
                        )
                    )
                    handled.add(path.resolve())
            for path in direct_images(split_root, request.extensions):
                samples.append(unclassified_sample(path, root, split_name))
                handled.add(path.resolve())
        for path in sorted(root.rglob("*")):
            if not is_image_file(path, request.extensions):
                continue
            if path.resolve() in handled:
                continue
            samples.append(unclassified_sample(path, root, ""))
        return sorted(samples, key=lambda sample: sample.path)


register_layout(SplitFolderLayout())
