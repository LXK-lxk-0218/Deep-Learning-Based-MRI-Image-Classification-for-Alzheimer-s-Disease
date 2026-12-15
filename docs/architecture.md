# 架构与产物契约

## 1. 分层图

```text
入口层  cli.py
        └── commands/   自动发现的子命令：prepare / train / evaluate / predict / compare / catalog
              │
流程层  data/pipeline     扫描 → 划分 → 检查 → 剔除 → 再检查 → 发布快照
        train/            配置、增强组装、Dataset、训练循环
        evaluate/         最终评估、确定性报告、同快照对比
        infer/            单图/文件夹推理
              │
能力层  data/{layouts,checks,splits,snapshot,stats,config}
        models/           模型注册表、清单、zoo/ 每族一个文件
        model_io/         模型包读写、预处理方案、共享读图
        metrics.py        分类指标
              │
基础层  common/           路径、严格 YAML、schema、计时、运行目录、日志、注册表、Git 信息
              │
包外    configs/（只读配置）   data/raw（只读原始数据）   data/processed（快照）
        runs/（每次运行独立）    reports/（发布的评估报告）
```

依赖只向下：`commands → 流程 → 能力 → common`。`evaluate` 和 `infer`
都不导入 `train`；训练、评估和推理都经由 `model_io` 读写模型包/预处理。
这些规则由 `tests/architecture/` 的 AST 测试守住，不依赖文档自觉。

## 2. 关键流程

```text
原始图像
  → layout 发现（保留未知类别为 label=-1）
  → snapshot.scan 一次读取：内容 SHA-256、尺寸、模式、像素和/平方和
  → split：source / random / stratified
  → checks：只读元数据表，不重新打开图片
  → exclude.yaml 显式剔除
  → checks 再检查（防止剔除后破坏划分覆盖）
  → snapshot：table.csv + files.csv + manifest.json（内容指纹）
  → train：按 train 统计量构造预处理，只 fit train，val 早停
  → model.pt：权重 + 模型记录 + 预处理方案 + 类别表 + 快照指纹 + 配置/代码版本
  → evaluate：核对快照/数据，只在 test 上计算最终指标
  → reports/：确定性 JSON/Markdown，加单独的成本文件
  → predict：读模型包，单图或文件夹，坏输入逐张记录
```

## 3. 数据子包（X1 / X9）

| 子包 | 职责 | 公开入口 |
|---|---|---|
| `layouts` | 目录/文件名组织形式 | `LAYOUTS`、`register_layout`、`LayoutRequest` |
| `checks` | 一项检查一个目录，自动发现/注册 | `CHECKS`、`register_check`、`run_checks` |
| `splits` | source/random/stratified | `SPLITS`、`register_split` |
| `snapshot` | 单次扫描、快照、指纹 | `scan_files`、`load_snapshot`、`snapshot_fingerprint` |
| `stats` | 仅用 train 的均值/标准差 | `compute_train_stats` |
| `config` | 严格数据集配置、剔除清单 | `load_dataset_config`、`load_exclude_list` |
| `pipeline` | 串联数据阶段 | `prepare_dataset` |

子包之间跨边界只导入包级公开接口；架构测试会拒绝
`data.layouts.base` 形式上从其他子包直接伸手。数据集配置可以显式选择
`folder` / `filename` / `split_folder` / `split_filename`，未知类别不会被
扫描流程丢掉：它保留在审计表中且 `label=-1`，由 `known_class` 检查报告并
阻断快照发布，除非被 `exclude.yaml` 显式剔除。

`prepare` 只有一次图片解码扫描。检查器的字段声明和读取方式在
`data/checks/base.py`；检查实现不导入 PIL、numpy 或文件路径库。
`tests/unit/test_pipeline.py::test_prepare_reads_every_image_once` 和
`tests/unit/test_checks.py` 分别守住端到端和组件级的一次读取。

## 4. 配置与事实计数

- 数据集事实在 `configs/datasets/alzheimer_mri/dataset.yaml`：类别表、
  通道、源尺寸、布局、划分方式/比例、检查项和参数、剔除清单。
- 模型事实在 `configs/models.yaml`：启用状态、模块、权重、架构参数、
  输入通道、归一化方式和推荐训练配置路径。输入尺寸按 X6 放在
  `configs/train/*.yaml`，不再绑在模型清单上。
- 训练事实在 `configs/train/*.yaml`：模型名、seed、输入尺寸、batch、
  workers、增强列表及参数、优化器、调度器、epoch、早停、损失权重和 device。
- 读取配置时严格校验未知键/类型/枚举/重复键；错误消息形如
  `configs/train/resnet18.yaml › optimizer.lr: ...` 或
  `... › seed: 未知字段，是不是想写 'seed'？`。`yes/no` 不再被 YAML
  静默认作布尔值，必须写 `true/false`。
- 归一化方案只由一个函数 `build_preprocess_plan` 从“模型通道声明 +
  训练集统计量 + 训练输入尺寸”生成，训练、评估、推理都读同一个
  `model_io.images` 预处理路径；没有第二个读图实现。

## 5. 产物契约

### 5.1 快照（`data/processed/snapshots/<fingerprint16>/`）

| 文件 | 写入者 | 字段/内容 | 读取者 |
|---|---|---|---|
| `table.csv` | data pipeline | `path,class_name,label,source_split,split` | train/evaluate/infer 查真实类别 |
| `files.csv` | data pipeline | `path,sha256,width,height,channels,mode,decode_ok,decode_error,pixel_sum,pixel_sumsq,pixel_count` | 快照核对、检查/统计 |
| `manifest.json` | data pipeline | 数据集、快照指纹、算法、表文件、数据根、配置/剔除来源、计数、stats、类别表、图像规格、布局、划分、检查摘要 | train/evaluate/compare |
| `stats.json` | data pipeline | 仅 train 的每通道均值/标准差、像素数 | train 生成预处理方案 |
| `checks.json` / `checks.md` | data pipeline | 每项检查的 level/code/message/sample_paths 和耗时 | 人审阅、证据 |
| `checks_pre_exclusion.json` | data pipeline | 剔除前的完整审计报告 | 追溯剔除原因 |
| `excluded.csv` | data pipeline | 路径、原因、SHA-256 | 人审阅 |
| `effective_config.yaml` | data pipeline | 实际生效的数据配置 | 追溯/复现 |

快照指纹由规范化后的表（路径、类别、label、source_split、split、文件
内容 SHA-256）整体计算；文件内容或标签/划分改变，指纹就改变。
`latest.json` 指向最新成功发布的快照。下游加载时先重新计算表和文件指纹；
训练/评估再核对原始文件 SHA-256，对不上就停止。

### 5.2 模型包（`runs/train/<dataset>/<time>-<model>/model.pt`）

模型包是训练和消费方唯一的约定，字段：

```text
format_version
model: {name, module, params, input_channels}
state_dict
preprocessing: {source{channels,height,width}, model{...}, normalization, mean, std}
classes: [{name,label}, ...]
snapshot_fingerprint
dataset
config_fingerprint          # 训练配置
code_version                # git commit / dirty
train_config
training_summary
created_at
```

评估和推理只从模型包取预处理、类别和架构记录，不导入 `train`。
`model_io.package` 校验格式版本、字段、类别 label 连续性和快照指纹，
`model_io.loading.build_from_record` 在推理时以 `weights=None` 重建结构，
再 `load_state_dict`，避免推理时重新下载预训练权重。

### 5.3 运行目录（`runs/<stage>/<dataset>/<time>-<model>/`）

每个命令运行一个独立目录，包含 `run.yaml` 和 `run.log`：

```text
stage, dataset, model, command, started_at, finished_at,
status, exit_code, elapsed_seconds,
config_fingerprint, snapshot_fingerprint, git{commit,dirty},
各命令附加字段
```

未捕获异常写入日志和 `run.yaml` 的 `error`；同一目录不会覆盖。全项目只有
`common/timing.py` 可以调用时钟，检查、每轮训练、评估和推理计时都进入
对应报告/记录。

### 5.4 评估发布物（`reports/<dataset>/<model>/`）

- `metrics.json`：模型、数据集、split、快照指纹、训练配置指纹、参数量、
  模型包大小、accuracy、macro_f1、每类 precision/recall/F1/support、
  混淆矩阵、评估口径。不含实际耗时，保证同一模型包重跑内容不变。
- `report.md`：上述内容的人类可读版本。
- `predictions.csv`：`path,true_label,true_class,predicted_label,predicted_class,confidence,probabilities`。
- `cost.json`：参数量之外的单张前向耗时、test 推理耗时、设备等可变成本。
- `reports/<dataset>/comparison.md/json`、`baselines.json`：只允许比较
  相同 dataset、相同 snapshot fingerprint 的报告；否则拒绝。

最终报告由代码生成，不手工填数字。test 只做最终评估；train 的 val 负责
早停/选 epoch。

## 6. 扩展项落点

| 扩展 | 落点 | 守住它的测试 |
|---|---|---|
| X1 数据子包分层 | `data/{layouts,checks,splits,snapshot,stats,config,pipeline}` | `tests/architecture/test_layers.py` |
| X2 训练/评估/推理解耦 | `model_io/` + 模型包契约 | 架构测试、模型包往返测试、共享读图测试 |
| X5 运行记录/日志/计时 | `common/run.py`、`common/timing.py`、各命令 | `tests/unit/test_run.py`、训练/检查计时字段 |
| X6 训练配置系统 | `configs/train/*.yaml`、`train/config.py`、`train/augmentations.py` | 配置测试、增强链测试、e2e |
| X7 命令注册与插件可见 | `commands/registry.py`、`pyproject.toml` 入口、`common/plugins.py` | `tests/unit/test_cli.py`、catalog |
| X9 检查只读一次 | `snapshot.scan` 一次读取，检查只消费元数据 | 只读一次测试 |
| X22 架构测试 | `tests/architecture` | 每次破坏实验均应变红（见自评表） |

## 7. 设计取舍摘要

- 每次只发布一个指定快照；不把 `data/processed` 变成隐式“最新版本”的
  多版本管理系统，快照按内容指纹保留。
- 不引入 DVC、MLflow、FastAPI 或视频/摄像头输入：本项目的任务主线不需要，
  且会增加不可复现的运维面。取舍见 ADR 0004。
- 训练、评估、推理的边界不靠口头约定，由导入方向测试、模型包格式
  校验和快照指纹校验共同守住。
