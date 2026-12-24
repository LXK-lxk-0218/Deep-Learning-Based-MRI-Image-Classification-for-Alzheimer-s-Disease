# 基于深度学习的阿尔茨海默病 MRI 图像分类

面向课程工程化验收的 3 类 MRI 图像分类项目：从数据准备、训练、模型包到
评估、对比和推理，全部通过统一命令行完成。项目重点不是单次准确率，而是
可复现、可追溯、可扩展的结构。

> 两人小组项目：组长胡浩然、组员李玺凯，贡献比例各 50%，分工见
> [docs/team.md](docs/team.md)。学号、组内 PR 评审和成员独立提交等课程
> 材料尚未补齐，已在文档中如实标注。项目仅用于课程与研究，不用于临床诊断。

## 1. 场景与边界

- **谁、在什么时候、拿结果做什么**：课程研究小组在每周模型评审时，
  对预处理好的 128×128 MRI 切片进行三类分类，据此决定哪些 `Mild_Demented`
  样本优先进入人工复核、是否值得继续下一轮实验。
- **更贵的错误**：把 `Mild_Demented` 错判为 `Non_Demented` 或
  `Very_Mild_Demented`（漏判 / 低估）比把非痴呆误报为轻度更贵。
- **主指标**：宏 F1。类别不均衡时准确率会被多数类主导；宏 F1 同时看三类。
  `Mild_Demented` 的每类召回率作为重点解释指标。
- **测试集政策**：早停和模型选择只使用 `val`；`reports/` 中的 `test`
  结果是最终评估，不反向用于调参。
- **明确不做**：不做临床诊断；不声称检测本数据集缺失的
  `Moderate_Demented` 类别；不把无病人编号的切片声称为病人级验证；
  不接入摄像头、视频或在线服务；不在测试集上调参或挑模型。

## 2. 数据集

来源：[Alzheimer Brain MRI — Mohibur Rahman Rifat (Kaggle)](https://www.kaggle.com/datasets/mohiburrahmanrifat/alzheimer)，
Kaggle 元数据标注为 **CC0 1.0 Public Domain**，由原始四分类数据预处理为
三分类。项目只使用以下版本：

| 类别 | 全量 | train | val | test |
|---|---:|---:|---:|---:|
| `Non_Demented` | 3,200 | 2,240 | 480 | 480 |
| `Very_Mild_Demented` | 2,240 | 1,568 | 336 | 336 |
| `Mild_Demented` | 896 | 627 | 134 | 135 |
| **合计** | **6,336** | **4,435** | **950** | **951** |

- 图像均为 128×128 灰度 JPEG；原始类别表没有 `Moderate_Demented`。
- 采取数据集作者给出的固定 train/val/test 切分，不重新随机划分。
- 用户提供的 `archive.zip` 还包含两份重复的 6,336 张原始图和
  `Alzheimer_Split -with Augment` 的 6,000 张增强训练图。项目只取
  `Alzheimer_Split/Alzheimer_Split` 的 6,336 张原始图；增强在训练时按配置
  在线进行，防止预增强副本跨划分泄漏。
- 原始压缩包 SHA-256：
  `96ffbaf43ca80905212c900e5b594e9b0e31acf0d55d34f61d2fdb704b6f45b0`
  （123,881,080 字节，用户提供版本）。
- 规范 `Alzheimer_Dataset_Details.csv` SHA-256：
  `1607ed354767cadfec6e29b010cf0e86e3ad6d8b7fc0f74f9a9f77c004447a94`。

### 获取并准备原始数据

原始数据不进入 Git。推荐用浏览器或 Kaggle API 下载后，在项目根目录执行
以下命令；脚本会自动识别压缩包中的规范
`Alzheimer_Split` 目录并只解压 6,336 张原始图：

```powershell
py -3.13 scripts/prepare_raw.py `
  --archive "E:\微信文件\xwechat_files\wxid_kxlu0t9ep0yh22_cb7a\msg\file\2026-12\archive.zip" `
  --expected-sha256 96ffbaf43ca80905212c900e5b594e9b0e31acf0d55d34f61d2fdb704b6f45b0
```

如果从 Kaggle 重新下载，压缩包的 SHA-256 可能因平台打包方式而不同；
去掉 `--expected-sha256` 即可，但仍应核对统计为 6,336 张。准备后的目录应
满足 `data/raw/alzheimer_mri/{train,val,test}/<class>/*.jpg`。
`data/` 已被 `.gitignore` 排除。

## 3. 环境

本项目按任务要求**不使用 uv 创建虚拟环境**，直接使用本机
**Python 3.13.5**（`C:\Users\Lenovo\AppData\Local\Programs\Python\Python313\python.exe`）。
依赖以 `requirements.lock` 精确锁定，Python 版本由
`.python-version` 和 `pyproject.toml` 的 `requires-python` 固定。

```powershell
py -3.13 --version
py -3.13 -m pip install -r requirements.lock
py -3.13 -m pip install -e . --no-deps
mri-cls --version
```

也可以用一条命令完成同样的安装（脚本内部仍使用 pip，不创建虚拟环境）：

```powershell
py -3.13 scripts/install_env.py
```

也可以始终用 `py -3.13 -m alzheimer_mri` 调用同一个入口。训练
ResNet-18 / MobileNetV3-Small 时会使用 torchvision 的 ImageNet
预训练权重；本机缓存已准备好 ResNet-18 与 MobileNetV3-Small 权重。
在没有缓存且不能访问 `download.pytorch.org` 的机器上，需要先准备缓存，
否则训练会报错而不是悄悄使用随机权重。

为什么不用 uv、为什么采用全局 Python、代价是什么，见
[ADR 0001](docs/adr/0001-python3135-global-env.md)。

## 4. 从数据到预测

以下命令都在项目根目录执行。先准备数据：

```powershell
mri-cls prepare --dataset alzheimer_mri
```

预期产物：`data/processed/latest.json`、`data/processed/snapshots/` 下按
内容指纹命名的快照、`runs/prepare/alzheimer_mri/` 下的运行记录和日志。
当前数据版本为 6,336 张，快照指纹为
`ca29358710f80652511c840a6a476b005316918db33b813b00ec7d31cf0ec725`。

训练三个模型（每次训练是一个独立目录，不互相覆盖）：

```powershell
mri-cls train --dataset alzheimer_mri --config configs/train/small_cnn.yaml
mri-cls train --dataset alzheimer_mri --config configs/train/resnet18.yaml
mri-cls train --dataset alzheimer_mri --config configs/train/mobilenet_v3_small.yaml
```

训练配置可临时覆盖，例如：

```powershell
mri-cls train --dataset alzheimer_mri `
  --config configs/train/resnet18.yaml `
  --epochs 3 --batch-size 16 --lr 0.0002 --input-height 128 --input-width 128
```

每个训练运行目录包含 `model.pt`、`history.csv`、`training_report.md`、
`curves.png`、`run.yaml` 和 `run.log`。`model.pt` 是自包含模型包，记录
权重、模型名与架构参数、预处理方案、类别表、训练配置、快照指纹和代码
版本。

对每个模型包在固定的 `test` 上做最终评估（把下面路径换成训练输出的实际
运行目录；不指定 `--run` 时只会在同一数据集的最新训练运行中查找）：

```powershell
mri-cls evaluate --run runs/train/alzheimer_mri/<run-small-cnn> --dataset alzheimer_mri
mri-cls evaluate --run runs/train/alzheimer_mri/<run-resnet18> --dataset alzheimer_mri
mri-cls evaluate --run runs/train/alzheimer_mri/<run-mobilenet> --dataset alzheimer_mri
```

评估报告由代码写入 `reports/alzheimer_mri/<model>/`：
`metrics.json`、`report.md`、`predictions.csv`、`cost.json`；新的评估运行
记录在 `runs/evaluate/alzheimer_mri/`。同一快照、同一数据集的三个模型
对比表由下面的命令生成：

```powershell
mri-cls compare --dataset alzheimer_mri
```

对比报告包含模型排名、参数量、模型包大小、单张前向耗时、朴素基线和
结论。评估的确定性文件（`metrics.json`、`report.md`、`predictions.csv`）
不写入实际耗时；耗时单独记在 `cost.json`，因此删掉报告重跑同一模型包
不会因为机器时间不同而改变指标报告。

推理：

```powershell
# 文件夹
mri-cls predict --run runs/train/alzheimer_mri/<run-resnet18> `
  --source data/raw/alzheimer_mri/test/Mild_Demented

# 单张图
mri-cls predict --run runs/train/alzheimer_mri/<run-resnet18> `
  --source data/raw/alzheimer_mri/test/Mild_Demented/mild_104.jpg
```

`predictions.csv` 的列为 `path,status,predicted_class,probability,true_class,error`。
文件夹中的坏图、通道不符或尺寸不符会生成 `status=error` 的行及原因；
如果没有任何有效样本，命令以失败状态退出。目录中若存在与模型包快照匹配
的图像，会按内容哈希查表附上 `true_class`。输出默认在
`runs/predict/alzheimer_mri/<run>/`，也可以用 `--output` 指定。

质量门是一条命令：ruff lint、ruff format 检查和 pytest 全绿才通过：

```powershell
py -3.13 scripts/quality_gate.py
```

### 一键演示（答辩 / 课堂展示）

双击 `scripts/demo.cmd`，默认只演示三段：`5/8` 三模型对比、`6/8` 质量门、
`7/8` 训练 1 轮（small_cnn 1 个 epoch）。每段前暂停，按 Enter 继续、输入
q 退出，结束时打印各段耗时。

```powershell
pwsh -File scripts/demo.ps1            # 默认：5/8 + 6/8 + 7/8
pwsh -File scripts/demo.ps1 -SkipTrain # 同上，跳过训练
pwsh -File scripts/demo.ps1 -All       # 完整 8 段（含环境、catalog、prepare、predict、追溯）
pwsh -File scripts/demo.ps1 -Only 5,6  # 自定义段号（0-8）
pwsh -File scripts/demo.ps1 -Auto      # 不暂停，自动跑完（自测）
```

默认三段在本机实测约 33 秒（对比 5 秒、质量门 10 秒、训练 17 秒）。
脚本不会重训三个模型、不改写 Git 历史；只有 `7/8` 会在 `runs/` 下新增一个
一次性的训练目录，`runs/` 已被 `.gitignore` 排除。

## 5. 目录与维护入口

```text
configs/
  datasets/alzheimer_mri/{dataset.yaml,exclude.yaml}
  models.yaml
  train/{small_cnn,resnet18,mobilenet_v3_small}.yaml
src/alzheimer_mri/
  common/      路径、严格 YAML、配置 schema、计时、运行目录、注册表、图像解码
  data/
    layouts/    folder / filename / split_folder / split_filename
    checks/     一项检查一个目录，自动发现和注册
    splits/     source / random / stratified
    snapshot/   单次扫描、内容指纹、快照读写
    stats/      只用训练集算均值和标准差
    config/     数据集配置与剔除清单
    pipeline/   扫描 → 划分 → 检查 → 剔除 → 检查 → 发布快照
  models/       模型注册表、严格清单、zoo/ 每族一个文件
  model_io/     模型包读写、预处理方案、共享读图
  train/        训练配置、增强注册表、Dataset、训练循环
  evaluate/     最终评估、确定性报告、同快照比较
  infer/        单图/文件夹预测
  commands/     自动发现的统一入口子命令
  cli.py
tests/{unit,architecture,e2e}/
docs/{design,architecture,team,self-assessment}.md 与 docs/adr/
reports/        代码生成的最终报告
scripts/        quality_gate.py、prepare_raw.py
```

新增数据集、模型、检查、划分、增强或子命令的改动成本，见
[CONTRIBUTING.md](CONTRIBUTING.md)。架构分层和四类产物契约见
[docs/architecture.md](docs/architecture.md)。

## 6. 结果

最终评估、同快照对比和朴素基线由代码生成在：

- [reports/alzheimer_mri/comparison.md](reports/alzheimer_mri/comparison.md)
- [reports/alzheimer_mri/comparison.json](reports/alzheimer_mri/comparison.json)
- `reports/alzheimer_mri/<model>/metrics.json` 和 `report.md`

朴素基线（test，951 张）：多数类 `Non_Demented` 的准确率 0.504732、
宏 F1 0.223620；均匀随机（seed 42）的准确率 0.355415、宏 F1 0.336366。
最终模型数字如下（直接来自 `reports/`，由 `evaluate`/`compare` 计算）：

| 模型 | best val accuracy | test 宏 F1 | test 准确率 | 参数量 | 模型包字节 |
|---|---:|---:|---:|---:|---:|
| `resnet18` | 0.987368 | **0.986658** | **0.987382** | 11,178,051 | 44,788,875 |
| `mobilenet_v3_small` | 0.909474 | 0.911002 | 0.910620 | 1,520,931 | 6,206,679 |
| `small_cnn` | 0.577895 | 0.474836 | 0.560463 | 23,715 | 104,670 |

`resnet18` 在相同快照、相同 test 上宏 F1 最高；它比其他模型大，
`mobilenet_v3_small` 的参数和模型包更小，`small_cnn` 是从零训练的轻量
基线但明显欠拟合。单张前向耗时的本次实测值及设备信息在
`reports/alzheimer_mri/comparison.md` 和各自 `cost.json` 中；该值会随
设备负载波动，不参与模型选择。选型只看 val，test 只用于最终报告。

## 7. 已知限制

- 只有 3 类，不能预测 `Moderate_Demented`；没有外部数据集验证。
- 数据集没有病人编号，官方随机切分无法保证同一病人的切片不跨划分；
  项目记录了这个已知风险，但不声称完成病人级去泄漏。
- 128×128 灰度、切片级标签，不能代表完整 3D 或临床工作流。
- 模型选择基于训练/验证实验，test 只作为最终报告，不保证因果可解释性。
- 全局 Python 环境的隔离性弱于虚拟环境，依赖通过精确锁文件和
  ADR 中的取舍声明来管理。

## 8. 复用声明

没有复用课程 steel-defect 仓库的代码。使用了公开数据集
`Alzheimer Brain MRI`（见上）和 PyTorch、torchvision、scikit-learn、
matplotlib 等开源库；数据不进入 Git。

## 9. 文档索引

- [问题定义与设计](docs/design.md)
- [架构与产物契约](docs/architecture.md)
- [ADR](docs/adr/)
- [协作约定](CONTRIBUTING.md)
- [团队分工与 50/50 贡献比例](docs/team.md)
- [自评表](docs/self-assessment.md)
