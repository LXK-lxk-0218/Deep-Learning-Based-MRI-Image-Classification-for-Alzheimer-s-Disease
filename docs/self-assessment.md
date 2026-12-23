# 自评表：阿尔茨海默病 MRI 分类小组

> 团队 2 人：组长胡浩然、组员李玺凯，组内约定贡献比例各 50%（分工见
> [team.md](team.md)）。本表按任务书要求列出证据、验证命令和预期输出；
> 所有数字都来自当前仓库的代码、测试或 `docs/evidence/` 中实际运行日志。
> 个人提交与 PR 评审缺口在第 5 节如实记录。

## 基础模块

| 模块 | 负责人 | 自评分 | 证据（文件路径） | 验证命令 | 预期输出 |
|---|---|---:|---|---|---|
| M1 问题定义与架构设计 | 胡浩然 | 10/10 | `docs/design.md`、`docs/architecture.md`、`docs/adr/`（4 条 ADR） | `Get-ChildItem docs/adr -Filter *.md` | 4 条编号 ADR + 索引；设计、架构图、场景、风险、基线和不做清单齐全 |
| M2 仓库骨架与分层 | 李玺凯 | 5/5 | `pyproject.toml`、`requirements.lock`、`.python-version`、`src/alzheimer_mri/`、`README.md` | `py -3.13 scripts/install_env.py`、`mri-cls --help` | 安装脚本成功；入口列出 prepare/train/evaluate/predict/compare/catalog |
| M3 配置与校验 | 李玺凯 | 5/5 | `configs/`、`src/alzheimer_mri/common/yaml_io.py`、`common/schema.py`、`tests/unit/test_config.py` | `py -3.13 -m pytest tests/unit/test_config.py` | 10 个配置测试全部通过；错误包含文件 › 字段和“是不是想写” |
| M4 数据流水线 | 李玺凯 | 10/10 | `src/alzheimer_mri/data/`、`data/processed/snapshots/`、`tests/unit/test_pipeline.py` | `mri-cls prepare --dataset alzheimer_mri` | 6,336 张，train/val/test=4,435/950/951，快照指纹 `ca2935…ec725`，`latest.json` 更新 |
| M5 模型清单与训练 | 胡浩然 | 10/10 | `configs/models.yaml`、`configs/train/`、`src/alzheimer_mri/models/`、`train/` | `mri-cls catalog`（再按 README 训练） | 列出 `small_cnn`、`resnet18`、`mobilenet_v3_small`；训练目录生成 `model.pt`、`history.csv`、`curves.png` |
| M6 模型包与评估 | 胡浩然 | 5/5 | `src/alzheimer_mri/model_io/`、`evaluate/`、`tests/e2e/test_pipeline.py` | `mri-cls compare --dataset alzheimer_mri` | 生成 `reports/alzheimer_mri/comparison.md/json`；不同快照拒绝比较 |
| M7 推理入口 | 李玺凯 | 5/5 | `src/alzheimer_mri/infer/predictor.py`、`tests/unit/test_inference.py` | `py -3.13 -m pytest tests/unit/test_inference.py` | 坏图、RGB 三通道图、尺寸不符图逐张记录；空目录报错 |
| M8 测试与质量门 | 李玺凯 | 5/5 | `tests/`、`scripts/quality_gate.py`、`docs/evidence/` | `py -3.13 scripts/quality_gate.py` | 58 passed，最后一行 `QUALITY GATE: ALL GREEN`；破坏实验变红见下表 |
| M9 团队协作 | 胡浩然（组长） | 2/5 | `docs/team.md`、`CONTRIBUTING.md` | `Get-Content docs/team.md` | 分工表已填实名与 50/50 比例、`CONTRIBUTING.md` 齐全（2 分）；缺组内 PR/MR 评审留痕和胡浩然本人提交，按任务书暂不计满 |

基础自评：**57/60**（M9 计 2 分；缺口见第 5 节）。

## 扩展项

认领路线：架构改进合计 40 分，两人各 20 分。

| 编号 | 档位 | 负责人 | 证据 | 验证命令 | 预期输出 | 变更成本（从零实现，无旧骨架改前值；A 类附当前成本） |
|---|---|---:|---|---|---|---|
| X1 | 5 | 李玺凯 | `src/alzheimer_mri/data/{layouts,checks,splits,snapshot,stats,config,pipeline}/`、`tests/architecture/test_layers.py` | `py -3.13 -m pytest tests/architecture/test_layers.py tests/unit/test_layouts.py tests/unit/test_checks.py` | 全部通过；每项检查一个目录、自动注册；跨子包内部导入变红 | 加一个检查：改 0 个既有 Python 文件；新增 1 个检查目录 + 1 个 YAML checks 条目（1 个文件、1 处） |
| X2 | 5 | 胡浩然 | `src/alzheimer_mri/model_io/`、`common/images.py`、`tests/architecture/test_layers.py`、`tests/unit/test_models.py` | `py -3.13 -m pytest tests/architecture/test_layers.py tests/unit/test_models.py` | 全部通过；评估/推理导入 train 或训练外导入 Pillow 会变红 | 改共享读图/预处理规则：改 1 个能力文件（`common/images.py` 或 `model_io/images.py`）；训练/评估/推理调用方 0 个文件 |
| X5 | 5 | 李玺凯 | `common/run.py`、`common/timing.py`、`tests/unit/test_run.py`、`runs/` | `py -3.13 -m pytest tests/unit/test_run.py` | 2 个运行记录测试通过；失败异常写入 run.yaml 和 run.log | 改运行记录字段：改 1 个 `common/run.py` 文件；命令文件 0 个（统一走 `run_session`） |
| X6 | 10 | 胡浩然 | `configs/train/*.yaml`、`train/config.py`、`train/augmentations.py`、`tests/unit/test_models.py` | `py -3.13 -m pytest tests/unit/test_models.py::test_disabled_augmentation_is_not_in_the_transform_chain tests/unit/test_models.py::test_training_dataset_and_inference_share_one_preprocessing_path` | 2 个测试通过；停用的增强不在 Compose 链中 | 加训练实验：新增 1 个 YAML、0 个 Python；关增强只改 1 个 YAML 的 1 个 `enabled` 字段 |
| X7 | 5 | 胡浩然 | `commands/`、`common/plugins.py`、`tests/unit/test_cli.py`、`pyproject.toml` | `py -3.13 -m pytest tests/unit/test_cli.py` | 2 个测试通过；catalog 列出命令/布局/检查/划分/增强/模型；插件能新增命令 | 加一个子命令：新增 1 个 `commands/<name>.py`；修改 `cli.py` 0 处；entry point 插件测试未改已有命令文件 |
| X9 | 5 | 李玺凯 | `data/snapshot/scan.py`、`data/stats/__init__.py`、`tests/unit/test_checks.py`、`tests/unit/test_pipeline.py` | `py -3.13 -m pytest tests/unit/test_checks.py::test_checks_do_not_read_images_after_one_pass_scan tests/unit/test_pipeline.py::test_prepare_reads_every_image_once` | 2 个只读一次测试通过；每张图只打开一次 | B 类，不要求 A 类数字 |
| X22 | 5 | 李玺凯 | `tests/architecture/test_layers.py`、`docs/evidence/break-*.log` | `py -3.13 -m pytest tests/architecture/test_layers.py` | 9 个架构测试通过；9 个破坏实验日志均以 exit 1 结束 | F 类，不要求 A 类数字 |

扩展自评：**40/40**（X1、X2、X5、X6、X7、X9、X22）。

**合计自评：57 + 40 = 97/100**。最终以老师现场验收为准。

## 贡献比例与个人工作量

| 成员 | 角色 | 基础模块 | 扩展项 | 合计 | 贡献比例 |
|---|---|---|---:|---:|---:|
| 胡浩然 | 组长 | M1、M5、M6、M9 | X2、X6、X7 | 50 | 50% |
| 李玺凯 | 组员 | M2、M3、M4、M7、M8 | X1、X5、X9、X22 | 50 | 50% |

该比例是组内按任务书 100 分工作量对半认领的结果，不等于 Git 提交行数；
个人成绩仍按“小组成绩 − 个人扣分”计算。

## 最终运行结果

固定 test（951 张）上的最终结果由 `evaluate`/`compare` 生成，报告在
`reports/alzheimer_mri/`：

| 模型 | val best accuracy | test 宏 F1 | test 准确率 | 参数量 |
|---|---:|---:|---:|---:|
| `resnet18` | 0.987368 | **0.986658** | **0.987382** | 11,178,051 |
| `mobilenet_v3_small` | 0.909474 | 0.911002 | 0.910620 | 1,520,931 |
| `small_cnn` | 0.577895 | 0.474836 | 0.560463 | 23,715 |

多数类基线宏 F1 为 0.223620，均匀随机（seed 42）宏 F1 为 0.336366。
从零训练的小 CNN 欠拟合，作为轻量基线保留；ResNet-18 在同快照 test 上
宏 F1 最高。相关结论、代价和每类/混淆矩阵见
`reports/alzheimer_mri/comparison.md`、`resnet18/report.md` 等文件。

## A 类变更成本说明

本项目从零实现，没有课程 steel-defect 旧骨架，因此不能诚实地给出“改前”
旧代码数字。下表是当前仓库的变更成本，按文件/配置处计数：

| 项目 | 变更 | 需要改的既有代码 | 新增文件/配置 | 不变量/测试 |
|---|---|---|---|---|
| X1 | 加一个检查 | 0 个组织/检查运行器文件 | 1 个检查目录（`__init__.py`）、1 个 YAML `checks` 条目 | 自动发现；检查不读图片；跨子包公开接口 |
| X2 | 改变共享读图/预处理规则 | 1 个能力文件（`common/images.py` 或 `model_io/images.py`） | 如新增配置项再改方案文件 | 训练/评估/推理调用方 0 处；`model_io` 模型包契约不变 |
| X5 | 增加运行记录字段 | 1 个 `common/run.py` | 无 | 所有命令已统一调用 `run_session` |
| X6 | 增加训练实验/关闭增强 | 0 个 Python | 1 个训练 YAML；关闭增强改 1 个 `enabled` | 输入尺寸/超参不在模型清单；增强链测试 |
| X7 | 加一个子命令 | 0 个 CLI/parser 文件 | 新增 1 个 `commands/*.py` | `catalog` 自动列出；插件测试 |

`tests/architecture/test_layers.py` 把“评估/推理不得依赖训练”“common 不得
依赖业务包”“训练/评估/推理不得硬编码模型分支”等规则变成红灯检查。

## 破坏实验

所有日志都在 `docs/evidence/`，由实际命令运行生成；没有手改数字。

| 改坏了什么 | 变红的检查 | 提交/日志 |
|---|---|---|
| `evaluate/evaluation.py` 增加 `from alzheimer_mri.train.trainer import train_model` | `test_dependencies_only_point_downward`、`test_evaluation_and_inference_do_not_import_training`；质量门 `FAILED: tests`，exit 1 | [break-01](evidence/break-01-eval-imports-train.log) |
| `train/augmentations.py` 删除 `if not setting.enabled: continue` | `test_disabled_augmentation_is_not_in_the_transform_chain`；质量门 `FAILED: tests`，exit 1 | [break-02](evidence/break-02-disabled-augmentation-in-chain.log) |
| `common/timing.py` 增加业务包导入 | `test_dependencies_only_point_downward` | [break-03](evidence/break-03-common-imports-business.log) |
| `data/checks/readable` 增加 `print` | `test_library_code_does_not_use_print` | [break-04](evidence/break-04-print-in-data.log) |
| `data/checks/known_class` 直接调用 `time.perf_counter()` | `test_only_timing_module_calls_the_clock` | [break-05](evidence/break-05-manual-clock.log) |
| `train/trainer.py` 增加 `from PIL import Image` | `test_only_common_image_module_imports_pillow` | [break-06](evidence/break-06-pillow-outside-common-images.log) |
| 检查实现导入 `pathlib` | `test_check_implementations_do_not_import_file_or_image_libraries` | [break-07](evidence/break-07-check-imports-file-library.log) |
| `train/trainer.py` 增加模型名字符串常量 | `test_model_specific_names_do_not_leak_into_training_evaluation_or_inference` | [break-08](evidence/break-08-model-name-in-train.log) |
| `data/pipeline` 直接导入 `data.layouts.base` | `test_data_subpackages_use_only_public_package_boundaries` | [break-09](evidence/break-09-data-subpackage-boundary.log) |

## 复用声明

| 来源 | 复用了什么 | 本组改了什么 |
|---|---|---|
| 课程 steel-defect 仓库 | 没有复用源码 | 全部代码、测试、文档与配置为本项目编写 |
| Kaggle `Alzheimer Brain MRI` | 6,336 张原始图像与官方划分，按 CC0/原数据许可使用 | 重新做布局、检查、快照、模型、模型包、评估和推理工程；原始数据不进入 Git |
| PyTorch / torchvision / scikit-learn / matplotlib / PyYAML / Pillow | 运行库和 ImageNet 预训练权重 | 使用其 API，模型、训练、评估、推理逻辑为本项目编写 |

## 尚未完成和诚实边界

1. 学号、组名（按课程登记表补）；胡浩然本人账号下的有效提交（当前 3 个
   提交均来自 `LXK <734811675@qq.com>`）；
2. 每个基础模块至少一次组内 PR/MR 评审记录、组内互评表；
3. 病人编号缺失导致的分组划分/病人级泄漏验证；
4. 第四类 `Moderate_Demented` 和外部数据验证；
5. 本次没有使用课程数据 NEU-CLS 或脑 PET。
