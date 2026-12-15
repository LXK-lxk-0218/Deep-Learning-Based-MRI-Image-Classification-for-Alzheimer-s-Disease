"""Deterministic Markdown rendering of an evaluation payload."""

from __future__ import annotations

from typing import Any


def render_evaluation_markdown(payload: dict[str, Any]) -> str:
    metrics = payload["metrics"]
    classes = metrics["class_names"]
    lines = [
        f"# 评估报告：{payload['dataset']} / {payload['model']['name']}",
        "",
        f"- 数据快照指纹：`{payload['snapshot_fingerprint']}`",
        f"- 评估划分：`{payload['split']}`（模型选择只看 val）",
        f"- 样本数：{payload['data']['num_images']}",
        f"- 训练配置指纹：`{payload['training_config_fingerprint']}`",
        f"- 参数量：{payload['model']['parameter_count']:,}",
        f"- 模型包大小：{payload['model']['package_size_bytes']:,} 字节",
        "",
        "## 主指标",
        "",
        f"- 准确率：{metrics['accuracy']:.6f}",
        f"- 宏 F1（主指标）：{metrics['macro_f1']:.6f}",
        "",
        "## 每类指标",
        "",
        "| 类别 | precision | recall | F1 | support |",
        "|---|---:|---:|---:|---:|",
    ]
    for item in metrics["per_class"]:
        lines.append(
            f"| {item['name']} | {item['precision']:.6f} | "
            f"{item['recall']:.6f} | {item['f1']:.6f} | {item['support']} |"
        )
    lines.extend(
        [
            "",
            "## 混淆矩阵",
            "",
            "行是真实类别，列是预测类别。",
            "",
            "| 真实 \\ 预测 | " + " | ".join(classes) + " |",
            "|---|" + "---:|" * len(classes),
        ]
    )
    for name, row in zip(classes, metrics["confusion_matrix"], strict=True):
        lines.append(f"| {name} | " + " | ".join(str(value) for value in row) + " |")
    lines.extend(
        [
            "",
            "## 结论口径",
            "",
            "- test 只用于这里报告的最终评估；早停和模型选择只依据 val。",
            "- 类别不均衡，因此宏 F1 是主指标；Mild_Demented 的漏判代价高于误报。",
            "- 推理耗时在 `cost.json` 与对比报告中单独记录，不混入本确定性报告。",
            "- 本数据集只有 3 个类别且没有病人编号，结果仅用于课程/研究，不能用于临床诊断。",
            "",
        ]
    )
    return "\n".join(lines)
