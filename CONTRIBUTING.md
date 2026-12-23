# 协作与仓库约定

本文件同时面向新组员和编程智能体。本仓库由两人小组（组长胡浩然、组员
李玺凯，贡献比例各 50%）共同维护，下列约定用于分支、评审和提交。分工见
`docs/team.md`；学号、评审留痕和成员独立提交尚未补齐的部分已在该文件标注。

## 1. 环境与命令

- 使用本机 **Python 3.13.5**，按用户要求不使用 uv 创建虚拟环境。
- 依赖：`py -3.13 -m pip install -r requirements.lock`。
- 安装本项目：`py -3.13 -m pip install -e . --no-deps`。
- 统一入口：`mri-cls`，等价于 `py -3.13 -m alzheimer_mri`。
- 完成定义（Definition of Done）：
  1. `py -3.13 scripts/quality_gate.py` 全绿（ruff lint、ruff format
     check、pytest）；
  2. 新规则有测试，且至少能写出一次“改坏它、看它变红”的破坏实验；
  3. 不读取真实数据的测试仍然可以运行；
  4. 文档/命令/架构图与代码一致；
  5. 没有把 raw 数据、runs 产物、模型权重或密钥提交进 Git。

## 2. 分层和依赖

入口层 `cli.py` / `commands/` 只解析参数和调用流程；流程层
`data.pipeline` / `train` / `evaluate` / `infer` 串能力；能力层
`data.*` / `models` / `model_io` / `metrics` 可独立测试；基础层
`common` 不导入业务包。

- 依赖只能向下：`commands → flow → capability → common`。
- `evaluate` 和 `infer` 不能导入 `train`。
- 训练、评估、推理只能经 `model_io` 共享读图和模型包，不各写一份。
- 跨 data 子包只导入包级公开接口，不导入 `data.<sub>.base` 这类内部模块。
- 库代码禁止 `print`；用日志。只有 CLI/commands 和脚本可以向用户打印。
- 计时只用 `common.timing.Timer`；不要在业务代码中调用
  `time.perf_counter`。
- 训练/评估/推理里不写 `if model_name == "resnet18"` 这类模型分支；
  模型差异由模型模块和配置承担。

架构测试在 `tests/architecture/`，不是建议，而是质量门的一部分。

## 3. 命名和事实只写一处

- 数据集名用 `[a-z0-9][a-z0-9_-]*`；类别名与目录名一致。
- 配置里不写 Python 表达式或条件；需要逻辑就回到代码。
- 类别表、路径、学习率、数据规格等事实只放在对应配置文件，不在代码里
  再写一份。文档可引用，但不作为运行时事实源。
- 新增模型/检查/划分/增强/命令时优先新增文件，不改已有调用方。
- 快照、模型包、运行记录都不覆盖；每次运行独立目录。

## 4. 新增数据集

不改代码，只增加两份配置：

```text
configs/datasets/<name>/dataset.yaml
configs/datasets/<name>/exclude.yaml
```

`dataset.yaml` 指明根目录、类别表、通道、宽高、布局、划分、检查项和
剔除清单。布局登记在 `data/layouts/`：

- `folder`：按类别目录组织；
- `filename`：按文件名前缀分类（配置 `filename_prefixes`）；
- `split_folder`：数据集自带 train/val/test 目录；
- `split_filename`：数据集自带划分，文件名前缀分类。

接入新数据集时：

1. 把原始文件放到 `data/raw/<name>/`（不提交 Git）；
2. 复制一份配置并修改事实；
3. 运行 `mri-cls prepare --dataset <name>`；
4. 如果需要剔除样本，只写 `exclude.yaml` 并写原因，不在检查器里删除。

新增布局类型才需要在 `data/layouts/<new>.py` 登记实现，并补测试。

## 5. 新增模型

1. 在 `src/alzheimer_mri/models/zoo/<family>.py` 实现一个构造器：

   ```python
   @register_model("<name>")
   def build(*, num_classes, in_channels, weights=None, ...):
       ...
   ```

2. 在 `configs/models.yaml` 增加一段配置（启用、module、weights、params、
   input.channels/normalization、recommended_train_config）。
3. 在 `configs/train/` 增加训练 YAML（输入尺寸按 X6 放这里）。
4. `mri-cls catalog` 能看到它，`mri-cls train --config ...` 能构建；
   调用方不需要改。

停用模型只改 `enabled: false`。在 `load_train_config` 时，未知模型名、
已停用模型、未知参数会立即报错并指出配置字段。

## 6. 新增检查

每项检查一个目录：

```text
src/alzheimer_mri/data/checks/<check_name>/__init__.py
```

模块继承 `Check`，声明 `name`、检查需要的 `fields`、`defaults`，实现
`run(rows, params, context)`，返回 `Finding` 列表，并在模块末尾
`register_check(...)`。自动发现只扫描这个目录，不需要改检查运行器。

要求：

- 检查只消费扫描表；不要在检查里打开图片、读文件或重新算哈希。
- 检查只报告，不删除行；阻断的样本通过 `exclude.yaml` 显式剔除。
- 检查需要的新字段必须在扫描表契约里定义，并补“只读一次”测试。
- 在 `configs/datasets/*/dataset.yaml` 的 `checks` 里配置启用和参数；
  项目至少保持 4 项启用检查。

## 7. 新增划分/增强/命令

- 划分：在 `data/splits/` 新增策略对象并 `register_split`；配置的
  `split.method` 选择它。现有 `source`、`random`、`stratified`。
- 增强：在 `train/augmentations.py` 新增对象并登记；训练配置写名字和
  参数，`enabled: false` 时不进入 `Compose` 变换链。
- 子命令：新增 `commands/<name>.py`，调用 `register_command`，在
  `configure` 里声明参数，在 handler 里用 `run_session`。`cli.py` 不需要
  修改；插件也可以通过 `alzheimer_mri.plugins` entry point 注册。

## 8. 测试约定

- 单元测试只用测试里现造的小图（如 16×16），不读 `data/raw`，不需要 GPU。
- 每条关键规则至少有一个测试能在破坏后变红；不要写只断言“不是 None”的
  测试。
- 至少保留一个 `prepare → train 1 epoch → evaluate → predict` 的端到端冒烟。
- 新增报告字段时，更新对应 JSON/Markdown 渲染和测试；评估的确定性报告
  不要把实际耗时混入其中，耗时放 `cost.json` 或 run 记录。
- 真实数据规模/模型分数只能由命令运行产生；不在测试或文档中手填。

## 9. 分支、提交和评审

建议组队后每个基础模块/扩展项一条短分支，至少一次他人评审：

- 分支名：`feat/<module>-<short>`、`fix/<issue>-<short>`；
- 提交信息：说明改动和验证命令，例如
  `data: check unknown classes and record -1`；
- 合并前用质量门验证；PR 说明“改了什么、怎么验证、影响哪些模块”；
- 里程碑标签：`step-design`、`step-data`、`step-train`、`mid-review`、
  `final`。

当前 Git 历史仍集中在 `734811675@qq.com` 一个账号，组内尚未形成真实的分支
和 PR/MR 评审记录；后续按此流程补真实记录，不改写历史伪造他人提交。
