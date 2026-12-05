# CSV 数据说明

## 文件与用途

| CSV | 来源工作簿 / 工作表（Excel 未上传） | 行数 | 用途 |
|---|---|---:|---|
| [ECL_features_Pearson.csv](../data/ECL_features_Pearson.csv) | ECL_features_Pearson.xlsx / Features | 408 | v1，8 浓度 × 51 |
| [ECL_features.csv](../data/ECL_features.csv) | ECL_features.xlsx / Features | 400 | v2/v3，8 浓度 × 50 |
| [ECL_feature_real.csv](../data/ECL_feature_real.csv) | ECL feature-real.xlsx / Sheet1 | 24 | 实际样品，4 浓度 × 6 |
| [processed_data.csv](../data/processed_data.csv) | 原项目已有预处理输出 | 408 | v1 派生数据 |

三份导出 CSV 为 UTF-8，首行为列名，各 9 列；预处理文件共 14 列。导出保留原 Excel 的行序、已保存单元格数值和标签，未筛选、归一化或纠正标签。Excel 的 Pearson 工作表不参与训练，未导出。

## 字段

| 字段 | 含义 |
|---|---|
| Imax | 峰值发光强度 |
| trise | 上升时间 |
| tdecay | 衰减时间 |
| tpeak | 达峰时间 |
| RiseSlope | 上升斜率 |
| DecaySlope | 衰减斜率，原文件为负值 |
| FWHM | 半峰宽 |
| AUC | 曲线下面积 |
| lgC | 标准品对数浓度，回归目标 |
| 加标lgC | 实际样品加标对数浓度，用于预测后评价 |

代码按 `C = 10 ** lgC` 换算浓度。原始表未注明靶标名称和浓度单位，以实验记录为准，不补造单位。当前 CSV 未提供完整原始时序、批次或独立样本编号。

标准品浓度：`[-3, -2, -1.3, -1, -0.3, 0, 1, 1.6]`；实际加标浓度：`[-3, -2, -1, 0.3]`。

## 两份标准品的标签差异

相同 8 项特征在两份数据中存在不同 lgC 标注。Imax 仅供查找，**不是唯一 ID**，应同时比较 8 个特征。

| Imax | 408 行数据的 lgC | 400 行数据的 lgC |
|---:|---:|---:|
| 1064 | -1.0 | -2.0 |
| 3698 | -0.3 | 0.0 |
| 4616 | 1.6 | 1.0 |
| 4634 | 1.6 | 1.0 |
| 4713 | 1.0 | 1.6 |
| 4729 | 1.0 | 1.6 |

忽略浮点保存精度差异后，400 行中的 394 行特征与标签均对应，另 6 行特征对应但标签不同。本次保留原标签，需回实验记录核实哪个版本正确。因此 v1/v2 并非仅改变验证策略的严格对照。

## 来源与校验

[manifest.csv](../data/manifest.csv) 记录文件名、行列数、SHA-256 及来源工作表。仓库自带的文件检查不需要 Excel：

```bash
python tools/verify_project.py
```

若自行持有原始 Excel，可指定本机目录对照单元格值，或重新导出：

```bash
python tools/verify_project.py --source-dir "path/to/private/excel-directory"
python tools/export_datasets.py --source-dir "path/to/private/excel-directory"
```

这些工具不训练模型；重新导出会更新三份 CSV 和 manifest.csv。重新运行预处理也可能改变派生 CSV 的浮点序列化，现有 SHA-256 用于识别发布时的数据快照。
