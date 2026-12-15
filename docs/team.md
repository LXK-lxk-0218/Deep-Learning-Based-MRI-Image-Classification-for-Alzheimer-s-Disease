# 团队分工

> **当前状态**：个人准备版。任务书要求 3–5 人小组；本仓库在组队前先完成
> 工程实现与验收材料。真实组名、成员姓名、学号、Git 账号、组长和实际
> PR 评审记录尚未确定，因此本文件不虚构这些信息，也不把其他成员列为
> 已贡献。

## 1. 身份字段

| 字段 | 当前值 |
|---|---|
| 组名 | （待团队组建后填写） |
| 组长 | （待填写姓名/学号） |
| 成员 1 | （待填写姓名/学号/Git 账号） |
| 成员 2 | （待填写姓名/学号/Git 账号） |
| 成员 3 | （待填写姓名/学号/Git 账号） |
| 成员 4（如适用） | （待填写姓名/学号/Git 账号） |

本仓库当前的真实提交来自本机 Git 配置。组队后请用真实成员账号提交各自
负责的模块，并补 PR/MR 评审痕迹；不要修改历史去伪造他人提交。

## 2. 建议模块分工（负责人待填）

每人至少负责 1 个基础模块和 1 个扩展项。下表把本仓库已完成的基础模块
和规划认领的扩展项列出，负责人栏留给组队后按实际贡献填写。

| 范围 | 内容 | 负责人（待填） | 证据/入口 |
|---|---|---|---|
| 基础 M1 | 问题定义、架构与 ADR |  | `docs/design.md`、`docs/architecture.md`、`docs/adr/` |
| 基础 M2 | 仓库骨架与分层 |  | `pyproject.toml`、`src/alzheimer_mri/` |
| 基础 M3 | 配置与校验 |  | `configs/`、`tests/unit/test_config.py` |
| 基础 M4 | 数据流水线 |  | `src/alzheimer_mri/data/` |
| 基础 M5 | 模型清单与训练 |  | `src/alzheimer_mri/models/`、`train/` |
| 基础 M6 | 模型包与评估 |  | `model_io/`、`evaluate/` |
| 基础 M7 | 推理入口 |  | `infer/`、`commands/predict.py` |
| 基础 M8 | 测试与质量门 |  | `tests/`、`scripts/quality_gate.py` |
| 基础 M9 | 团队协作与评审 |  | 本文、`CONTRIBUTING.md`、待补的真实 PR |
| 扩展 X1 | 数据侧按职责分层（5 分） |  | `data/{layouts,checks,splits,snapshot,stats,config,pipeline}` |
| 扩展 X2 | 训练/评估/推理解耦（5 分） |  | `model_io/`、架构测试 |
| 扩展 X5 | 运行记录、日志与计时（5 分） |  | `common/run.py`、`common/timing.py` |
| 扩展 X6 | 训练配置与增强组装（10 分） |  | `configs/train/`、`train/augmentations.py` |
| 扩展 X7 | 命令注册与插件可见（5 分） |  | `commands/`、`common/plugins.py` |
| 扩展 X9 | 检查只读一次（5 分） |  | `data/snapshot/scan.py`、只读测试 |
| 扩展 X22 | 架构测试（5 分） |  | `tests/architecture/` |

## 3. 尚未由真实小组完成的部分（诚实记录）

1. 真实成员账号下的有效提交；
2. 每个基础模块至少一次组内 PR/MR 评审（个人准备版没有真实评审人）；
3. 组内互评表；
4. 导师要求的组名/学号/成员表。

以上补齐前，M9（团队协作）不应被自评为完成；它不影响其余模块和扩展项
的工程证据，但会影响团队协作分。个人准备版不虚构这些材料。
