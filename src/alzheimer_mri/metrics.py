"""Classification metrics shared by evaluation and tests."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


def compute_classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    class_names: Sequence[str],
) -> dict[str, Any]:
    true = np.asarray(list(y_true), dtype=np.int64)
    pred = np.asarray(list(y_pred), dtype=np.int64)
    if true.shape != pred.shape:
        raise ValueError("真实标签与预测标签数量不一致")
    if true.size == 0:
        raise ValueError("评估样本为空")
    labels = list(range(len(class_names)))
    matrix = confusion_matrix(true, pred, labels=labels)
    precision, recall, f1, support = precision_recall_fscore_support(
        true,
        pred,
        labels=labels,
        zero_division=0,
    )
    macro = precision_recall_fscore_support(
        true,
        pred,
        labels=labels,
        average="macro",
        zero_division=0,
    )
    accuracy = float(np.mean(true == pred))
    per_class = [
        {
            "label": label,
            "name": class_names[label],
            "precision": float(precision[label]),
            "recall": float(recall[label]),
            "f1": float(f1[label]),
            "support": int(support[label]),
        }
        for label in labels
    ]
    return {
        "accuracy": accuracy,
        "macro_f1": float(macro[2]),
        "per_class": per_class,
        "confusion_matrix": matrix.astype(int).tolist(),
        "support": [int(value) for value in support],
        "class_names": list(class_names),
    }
