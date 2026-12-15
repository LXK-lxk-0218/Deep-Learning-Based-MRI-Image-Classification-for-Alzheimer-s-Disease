# 评估报告：alzheimer_mri / mobilenet_v3_small

- 数据快照指纹：`ca29358710f80652511c840a6a476b005316918db33b813b00ec7d31cf0ec725`
- 评估划分：`test`（模型选择只看 val）
- 样本数：951
- 训练配置指纹：`3d0418f85fdfdb30843626f9dcbb4ecc0e1fd4511d2db4beb596f4a2270f443b`
- 参数量：1,520,931
- 模型包大小：6,206,679 字节

## 主指标

- 准确率：0.910620
- 宏 F1（主指标）：0.911002

## 每类指标

| 类别 | precision | recall | F1 | support |
|---|---:|---:|---:|---:|
| Non_Demented | 0.937901 | 0.912500 | 0.925026 | 480 |
| Very_Mild_Demented | 0.888889 | 0.880952 | 0.884903 | 336 |
| Mild_Demented | 0.874172 | 0.977778 | 0.923077 | 135 |

## 混淆矩阵

行是真实类别，列是预测类别。

| 真实 \ 预测 | Non_Demented | Very_Mild_Demented | Mild_Demented |
|---|---:|---:|---:|
| Non_Demented | 438 | 34 | 8 |
| Very_Mild_Demented | 29 | 296 | 11 |
| Mild_Demented | 0 | 3 | 132 |

## 结论口径

- test 只用于这里报告的最终评估；早停和模型选择只依据 val。
- 类别不均衡，因此宏 F1 是主指标；Mild_Demented 的漏判代价高于误报。
- 推理耗时在 `cost.json` 与对比报告中单独记录，不混入本确定性报告。
- 本数据集只有 3 个类别且没有病人编号，结果仅用于课程/研究，不能用于临床诊断。
