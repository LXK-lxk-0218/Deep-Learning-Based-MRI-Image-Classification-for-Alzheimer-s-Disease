"""Labeled image dataset and deterministic DataLoader construction."""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from alzheimer_mri.model_io.images import Augment, load_and_preprocess
from alzheimer_mri.model_io.preprocessing import PreprocessPlan


class LabeledImageDataset(Dataset[tuple[torch.Tensor, int]]):
    def __init__(
        self,
        rows: Sequence[dict[str, Any]],
        *,
        root: Path,
        plan: PreprocessPlan,
        augment: Augment | None = None,
    ) -> None:
        self.rows = list(rows)
        self.root = root
        self.plan = plan
        self.augment = augment

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        row = self.rows[index]
        relative = str(row["path"])
        image = load_and_preprocess(
            self.root / relative,
            self.plan,
            augment=self.augment,
            display_path=relative,
        )
        return image, int(row["label"])


def seed_worker(worker_id: int, *, base_seed: int) -> None:
    worker_seed = base_seed + worker_id
    np.random.seed(worker_seed)
    random.seed(worker_seed)
    torch.manual_seed(worker_seed)


def make_loader(
    rows: Sequence[dict[str, Any]],
    *,
    root: Path,
    plan: PreprocessPlan,
    augment: Callable[[torch.Tensor], torch.Tensor] | None,
    batch_size: int,
    num_workers: int,
    seed: int,
    shuffle: bool,
    device: str,
) -> DataLoader[tuple[torch.Tensor, torch.Tensor]]:
    dataset = LabeledImageDataset(rows, root=root, plan=plan, augment=augment)
    generator = torch.Generator()
    generator.manual_seed(seed)
    options: dict[str, Any] = {
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": num_workers,
        "pin_memory": device == "cuda",
        "generator": generator,
        "worker_init_fn": partial(seed_worker, base_seed=seed),
    }
    if num_workers > 0:
        options["persistent_workers"] = True
    return DataLoader(dataset, **options)
