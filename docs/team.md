# 团队分工

> **团队构成**：2 人小组。组长胡浩然，组员李玺凯，组内约定贡献比例各 50%。
> 本文记录团队自定的分工和贡献比例；任务书要求的学号、组内 PR/MR 评审
> 留痕和组内互评仍需按课程安排补齐，未补齐的部分在第 4 节如实列出。

## 1. 身份与贡献比例

| 字段 | 值 |
|---|---|
| 组名 | （待按课程登记表填写） |
| 组长 | 胡浩然（学号待填） |
| 组员 | 李玺凯（学号待填） |
| 人数 | 2 |
| 贡献比例 | 胡浩然 50% ／ 李玺凯 50% |
| 共同仓库 | https://github.com/LXK-lxk-0218/Deep-Learning-Based-MRI-Image-Classification-for-Alzheimer-s-Disease |

贡献比例的约定口径：项目按任务书的 100 分工作量（基础 60 + 扩展 40）
对半切分，两人各认领 50 分，见第 2 节；工作量与代码量大致对应，不按
Git 提交行数计算。

## 2. 模块分工（各 50 分）

### 胡浩然（组长）：50 分

| 范围 | 内容 | 分值 | 证据/入口 |
|---|---|---:|---|
| 基础 M1 | 问题定义、架构与 ADR | 10 | `docs/design.md`、`docs/architecture.md`、`docs/adr/` |
| 基础 M5 | 模型清单与训练 | 10 | `configs/models.yaml`、`configs/train/`、`src/alzheimer_mri/models/`、`train/` |
| 基础 M6 | 模型包与评估 | 5 | `model_io/`、`evaluate/` |
| 基础 M9 | 团队协作与评审（组长） | 5 | 本文、`CONTRIBUTING.md`、待补的真实 PR 记录 |
| 扩展 X2 | 训练/评估/推理解耦 | 5 | `model_io/`、`tests/architecture/` |
| 扩展 X6 | 训练配置与增强组装 | 10 | `configs/train/*.yaml`、`train/config.py`、`train/augmentations.py` |
| 扩展 X7 | 命令注册与插件可见 | 5 | `commands/`、`common/plugins.py` |
| **合计** | | **50** | |

### 李玺凯（组员）：50 分

| 范围 | 内容 | 分值 | 证据/入口 |
|---|---|---:|---|
| 基础 M2 | 仓库骨架与分层 | 5 | `pyproject.toml`、`requirements.lock`、`src/alzheimer_mri/` |
| 基础 M3 | 配置与校验 | 5 | `configs/`、`common/yaml_io.py`、`common/schema.py` |
| 基础 M4 | 数据流水线 | 10 | `src/alzheimer_mri/data/` |
| 基础 M7 | 推理入口 | 5 | `infer/`、`commands/predict.py` |
| 基础 M8 | 测试与质量门 | 5 | `tests/`、`scripts/quality_gate.py` |
| 扩展 X1 | 数据侧按职责分层 | 5 | `data/{layouts,checks,splits,snapshot,stats,config,pipeline}` |
| 扩展 X5 | 运行记录、日志与计时 | 5 | `common/run.py`、`common/timing.py` |
| 扩展 X9 | 检查只读一次 | 5 | `data/snapshot/scan.py`、只读测试 |
| 扩展 X22 | 架构测试 | 5 | `tests/architecture/` |
| **合计** | | **50** | |

## 3. 项目组成部分 ↔ 负责人

| 项目组成部分 | 主要内容 | 负责人 |
|---|---|---|
| 配置与仓库骨架 | `pyproject.toml`、依赖锁、严格 YAML 与 schema、统一入口 | 李玺凯 |
| 数据工程 | 布局、检查、划分、快照、统计、剔除清单、`prepare` | 李玺凯 |
| 模型与训练 | 模型库、模型清单、训练配置、增强组装、训练循环 | 胡浩然 |
| 模型包与评估 | `model_io` 模型包、预处理方案、test 评估、同快照对比 | 胡浩然 |
| 推理 | 单图/文件夹 `predict`、输入校验、`predictions.csv` | 李玺凯 |
| 工程质量 | 单元/架构/e2e 测试、质量门、运行记录与计时、破坏实验 | 李玺凯 |
| 设计与文档 | `design.md`、`architecture.md`、ADR、答辩材料 | 胡浩然 |
| 团队协作 | 分工表、`CONTRIBUTING.md`、评审与里程碑 | 胡浩然（组长） |

## 4. Git 历史现状与待补事项（如实记录）

1. **当前 3 个提交的作者/提交者都是 `LXK <734811675@qq.com>`**，即仓库
   主账号（GitHub `LXK-lxk-0218`，对应李玺凯）。胡浩然名下暂时还没有
   独立提交。
2. 按任务书第三部分，分工表里本人负责的模块在 Git 历史中找不到本人有效
   提交，每项个人 −5。因此**胡浩然需要用本人 GitHub 账号，对 M1、M5、
   M6、X6 等负责文件补真实提交或合并请求**；不要改写历史去伪造他人提交。
3. 任务书还要求每个基础模块至少一次组内 PR/MR 评审留痕、组内互评表和
   学号；这些材料尚未补齐。
4. 贡献比例 50/50 是组内约定；小组成绩仍按任务书证据打分，个人成绩 =
   小组成绩 − 个人扣分，所以第 2、3 条补齐后才能避免个人扣分。

上述缺口不影响已完成的工程证据，但会影响 M9（团队协作）得分。
