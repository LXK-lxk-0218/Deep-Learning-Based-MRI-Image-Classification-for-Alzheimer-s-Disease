"""Training loop, early stopping, model package creation, and curves."""

from __future__ import annotations

import csv
import logging
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import numpy as np
import torch
from matplotlib import pyplot as plt
from torch import nn

from alzheimer_mri.common.errors import CommandError
from alzheimer_mri.common.gitinfo import git_info
from alzheimer_mri.common.timing import Timer
from alzheimer_mri.data.config import DatasetConfig
from alzheimer_mri.data.snapshot.io import Snapshot
from alzheimer_mri.model_io.package import parameter_count, save_model_package
from alzheimer_mri.model_io.preprocessing import build_preprocess_plan
from alzheimer_mri.models.loading import build_model
from alzheimer_mri.train.augmentations import build_train_transform
from alzheimer_mri.train.config import TrainConfig
from alzheimer_mri.train.dataset import make_loader

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrainResult:
    package_path: Path
    best_epoch: int
    best_val_loss: float
    best_val_accuracy: float
    epochs_run: int
    early_stopped: bool
    device: str
    parameter_count: int


def resolve_device(requested: str) -> str:
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise CommandError("配置要求使用 cuda，但当前环境没有可用 GPU")
    return requested


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _class_weights(rows: list[dict[str, Any]], num_classes: int) -> torch.Tensor:
    counts = [0] * num_classes
    for row in rows:
        counts[int(row["label"])] += 1
    if any(count == 0 for count in counts):
        raise CommandError(f"训练集类别不完整，各类数量：{counts}")
    total = sum(counts)
    weights = [total / (num_classes * count) for count in counts]
    return torch.tensor(weights, dtype=torch.float32)


def _make_optimizer(config: TrainConfig, model: nn.Module) -> torch.optim.Optimizer:
    if config.optimizer.name == "adamw":
        return torch.optim.AdamW(
            model.parameters(),
            lr=config.optimizer.lr,
            weight_decay=config.optimizer.weight_decay,
        )
    return torch.optim.SGD(
        model.parameters(),
        lr=config.optimizer.lr,
        momentum=config.optimizer.momentum,
        weight_decay=config.optimizer.weight_decay,
    )


def _make_scheduler(
    config: TrainConfig,
    optimizer: torch.optim.Optimizer,
) -> torch.optim.lr_scheduler.LRScheduler | None:
    if config.scheduler.name == "none":
        return None
    if config.scheduler.name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=int(config.scheduler.t_max or config.epochs)
        )
    return torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=int(config.scheduler.step_size or 1),
        gamma=config.scheduler.gamma,
    )


def _train_one_epoch(
    model: nn.Module,
    loader: Any,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: str,
) -> tuple[float, float]:
    model.train()
    total_loss = 0.0
    total = 0
    correct = 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        batch = labels.size(0)
        total_loss += float(loss.item()) * batch
        total += batch
        correct += int((logits.argmax(dim=1) == labels).sum().item())
    return total_loss / max(total, 1), correct / max(total, 1)


@torch.inference_mode()
def _validate(
    model: nn.Module,
    loader: Any,
    criterion: nn.Module,
    device: str,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total = 0
    correct = 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images)
        loss = criterion(logits, labels)
        batch = labels.size(0)
        total_loss += float(loss.item()) * batch
        total += batch
        correct += int((logits.argmax(dim=1) == labels).sum().item())
    return total_loss / max(total, 1), correct / max(total, 1)


def _cpu_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def _write_history(path: Path, history: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(history)


def _write_training_report(
    path: Path,
    history: list[dict[str, Any]],
    *,
    model_name: str,
    best_epoch: int,
    early_stopped: bool,
) -> None:
    lines = [
        f"# 训练报告：{model_name}",
        "",
        f"- 最佳 epoch：{best_epoch}",
        f"- 实际训练 epoch：{len(history)}",
        f"- 是否早停：{early_stopped}",
        "",
        "| epoch | train_loss | train_acc | val_loss | val_acc | lr | 耗时（秒） |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in history:
        lines.append(
            f"| {row['epoch']} | {row['train_loss']:.6f} | "
            f"{row['train_accuracy']:.6f} | {row['val_loss']:.6f} | "
            f"{row['val_accuracy']:.6f} | {row['learning_rate']:.8f} | "
            f"{row['epoch_seconds']:.3f} |"
        )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def _plot_curves(path: Path, history: list[dict[str, Any]], model_name: str) -> None:
    epochs = [row["epoch"] for row in history]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(epochs, [row["train_loss"] for row in history], label="train")
    axes[0].plot(epochs, [row["val_loss"] for row in history], label="val")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss")
    axes[0].set_title(f"{model_name}: loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    axes[1].plot(epochs, [row["train_accuracy"] for row in history], label="train")
    axes[1].plot(epochs, [row["val_accuracy"] for row in history], label="val")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("accuracy")
    axes[1].set_title(f"{model_name}: accuracy")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def train_model(
    config: TrainConfig,
    dataset: DatasetConfig,
    snapshot: Snapshot,
    *,
    project_root: Path,
    run_dir: Path,
) -> TrainResult:
    set_seed(config.seed)
    device = resolve_device(config.device)
    num_classes = len(dataset.classes)
    logger.info(
        "构建模型 %s（%d 类，device=%s，输入 %dx%d）",
        config.model,
        num_classes,
        device,
        config.input_width,
        config.input_height,
    )
    model = build_model(
        config.model_entry,
        num_classes=num_classes,
        weights=config.model_entry.weights,
    )
    model.to(device)
    stats = snapshot.manifest["stats"]
    plan = build_preprocess_plan(
        model_channels=config.model_entry.input_channels,
        source_channels=dataset.image.channels,
        source_height=dataset.image.height,
        source_width=dataset.image.width,
        model_height=config.input_height,
        model_width=config.input_width,
        mean=stats["mean"],
        std=stats["std"],
        normalization=config.model_entry.normalization,
    )
    train_rows = [row for row in snapshot.rows if row["split"] == "train"]
    val_rows = [row for row in snapshot.rows if row["split"] == "val"]
    if not train_rows or not val_rows:
        raise CommandError("训练集或验证集为空，无法训练")
    augment = build_train_transform(config.augmentations)
    train_loader = make_loader(
        train_rows,
        root=snapshot.root,
        plan=plan,
        augment=augment,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        seed=config.seed,
        shuffle=True,
        device=device,
    )
    val_loader = make_loader(
        val_rows,
        root=snapshot.root,
        plan=plan,
        augment=None,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        seed=config.seed,
        shuffle=False,
        device=device,
    )
    weights = None
    if config.class_weight == "balanced":
        weights = _class_weights(train_rows, num_classes).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = _make_optimizer(config, model)
    scheduler = _make_scheduler(config, optimizer)
    best_loss = float("inf")
    best_state = _cpu_state_dict(model)
    best_epoch = 1
    best_accuracy = 0.0
    no_improve = 0
    early_stopped = False
    history: list[dict[str, Any]] = []

    for epoch in range(1, config.epochs + 1):
        learning_rate = float(optimizer.param_groups[0]["lr"])
        timer = Timer(f"epoch-{epoch}")
        with timer:
            train_loss, train_accuracy = _train_one_epoch(
                model, train_loader, criterion, optimizer, device
            )
            val_loss, val_accuracy = _validate(model, val_loader, criterion, device)
        if scheduler is not None:
            scheduler.step()
        improved = val_loss < best_loss - config.early_stopping.min_delta
        if improved:
            best_loss = val_loss
            best_state = _cpu_state_dict(model)
            best_epoch = epoch
            best_accuracy = val_accuracy
            no_improve = 0
        else:
            no_improve += 1
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "train_accuracy": round(train_accuracy, 6),
                "val_loss": round(val_loss, 6),
                "val_accuracy": round(val_accuracy, 6),
                "learning_rate": round(learning_rate, 10),
                "epoch_seconds": round(timer.elapsed_seconds, 6),
            }
        )
        logger.info(
            "epoch %d/%d train_loss=%.4f train_acc=%.4f val_loss=%.4f val_acc=%.4f seconds=%.2f",
            epoch,
            config.epochs,
            train_loss,
            train_accuracy,
            val_loss,
            val_accuracy,
            timer.elapsed_seconds,
        )
        if config.early_stopping.enabled and no_improve >= config.early_stopping.patience:
            early_stopped = True
            logger.info("早停：验证集 loss 连续 %d 个 epoch 未改善", no_improve)
            break

    if not history:
        raise CommandError("训练没有执行任何 epoch")
    history_path = run_dir / "history.csv"
    _write_history(history_path, history)
    _write_training_report(
        run_dir / "training_report.md",
        history,
        model_name=config.model,
        best_epoch=best_epoch,
        early_stopped=early_stopped,
    )
    _plot_curves(run_dir / "curves.png", history, config.model)

    parameter_total = parameter_count(model)
    model_record = {
        "name": config.model_entry.name,
        "module": config.model_entry.module,
        "params": dict(config.model_entry.params),
        "input_channels": config.model_entry.input_channels,
    }
    training_summary = {
        "best_epoch": best_epoch,
        "best_val_loss": round(best_loss, 6),
        "best_val_accuracy": round(best_accuracy, 6),
        "epochs_run": len(history),
        "early_stopped": early_stopped,
        "device": device,
        "parameter_count": parameter_total,
        "num_train": len(train_rows),
        "num_val": len(val_rows),
    }
    package_path = save_model_package(
        run_dir / "model.pt",
        model_record=model_record,
        state_dict=best_state,
        plan=plan,
        classes=[{"name": item.name, "label": item.label} for item in dataset.classes],
        snapshot_fingerprint=snapshot.fingerprint,
        dataset=dataset.name,
        config_fingerprint=config.fingerprint,
        code_version=git_info(project_root),
        train_config=config.raw,
        training_summary=training_summary,
    )
    return TrainResult(
        package_path=package_path,
        best_epoch=best_epoch,
        best_val_loss=best_loss,
        best_val_accuracy=best_accuracy,
        epochs_run=len(history),
        early_stopped=early_stopped,
        device=device,
        parameter_count=parameter_total,
    )
