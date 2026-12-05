# ECL-ML：基于电化学发光动力学特征的浓度预测

比较传统单峰值 `Imax` 标定与多特征机器学习回归，预测靶标对数浓度 `lgC`。包括留一浓度验证、同浓度随机划分，以及实际样品预测三组实验。

**本次仅发布 CSV 数据、代码和 Markdown 文档，未重新运行实验。** 已有结果以 Markdown 表格整理；原始 Excel、结果图片及历史 JSON/TXT 文件不上传。五个原脚本仅调整数据路径和 Excel → CSV 读取方式，保留原建模、特征选择、统计及绘图逻辑。

## 文档导航

| 需求 | 文档 |
|---|---|
| 每项结果的调用顺序、生成函数、输入与输出 | **[逐项复现指南](docs/REPRODUCE.md)** |
| 已有模型指标与实际样品结果 | [结果汇总](docs/RESULTS.md) |
| 数据字段、来源与标签差异 | [数据说明](docs/DATA.md) |
| 现有方法与历史结论的边界 | [限制说明](docs/LIMITATIONS.md) |
| 本次执行了哪些检查 | [检查记录](docs/VALIDATION.md) |

## 数据与已有结果

| 实验 | 输入及验证 | 已有结果摘要 | 原报告 |
|---|---|---|---|
| v1 | 408 条标准品；外层留一浓度；7 模型 | Imax-PLSR：R²=0.9511，RMSE=0.3148；多特征 SVR：MAE=0.2542 | [v1 报告](reports/CONCLUSIONS.md) |
| v2 | 400 条标准品；每浓度 35:15 随机划分；5 模型 | 多特征 RF：R²=0.9984，RMSE=0.0574 | [v2 报告](reports/CONCLUSIONS_v2.md) |
| real（v3） | 400 条标准品随机划分；Imax 单特征；24 个实际样品 | 测试 RF：R²=0.9983；实际 lgC=0.3 组 LR/RF 平均回收率=99.2%/50.1% | [实际样品报告](reports/CONCLUSIONS_real.md) |

数值引用发布前已有输出，**本次没有重新计算指标或绘图**。两份标准品存在部分标签差异，不能把结果变化完全归因于验证策略；详见[数据说明](docs/DATA.md)。

## 环境

使用 Python 3.9 或更高版本。精确的原实验依赖锁定未提供，`requirements.txt` 保留原依赖范围，不保证跨版本逐位复现数值。

```bash
git clone https://github.com/CIO202423/ECL-ML.git
cd ECL-ML
python -m venv .venv
```

Windows PowerShell：

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux / macOS：

```bash
source .venv/bin/activate
```

安装训练依赖：

```bash
python -m pip install -r requirements.txt
```

## 调用代码

仅列出命令，不启动实验：

```bash
python run_experiments.py --list
```

以下命令会实际开始计算，本次未执行：

```bash
# v1：预处理 → EDA → 留一浓度验证
python run_experiments.py --experiment v1

# v2：同浓度随机划分
python run_experiments.py --experiment v2

# v3：单特征模型与实际样品
python run_experiments.py --experiment real

# 顺序运行三组实验
python run_experiments.py --experiment all
```

也可直接运行原脚本，每张图及统计文件对应的命令、函数与输出位置详见[复现指南](docs/REPRODUCE.md)。新生成结果写入 `output/`、`output_v2/`、`output_real/`，均已被 Git 忽略。v1 预处理会更新派生数据 `data/processed_data.csv`。

## 文件结构

```text
ECL-ML/
├── run_experiments.py          # 统一调用入口
├── data_preprocessing.py       # v1 预处理
├── data_analysis.py            # v1 EDA
├── training.py                 # v1：7 模型 + 留一浓度
├── training_v2.py              # v2：5 模型 + 随机划分
├── training_real.py            # v3：Imax 单特征 + 实际样品
├── requirements.txt
├── data/
│   ├── ECL_features_Pearson.csv # 408 条标准品，v1
│   ├── ECL_features.csv         # 400 条标准品，v2/v3
│   ├── ECL_feature_real.csv     # 24 条实际样品，v3
│   ├── processed_data.csv       # 已有 v1 预处理输出
│   └── manifest.csv            # 数据来源、行列数及 SHA-256
├── reports/                   # 三份历史结论 Markdown
├── docs/                      # 逐项复现、结果表、数据与限制
└── tools/                     # CSV 校验、可选 Excel 导出
```

## 不训练模型的文件检查

```bash
python tools/verify_project.py
```

校验只依赖 Python 标准库，无需原始 Excel 或训练依赖。CSV 已附在仓库中，可以直接用于实验。

如果你另外持有原始 Excel，可自行指定本机目录重新导出或对照检查；原 Excel 不随仓库发布：

```bash
python tools/export_datasets.py --source-dir "path/to/private/excel-directory"
python tools/verify_project.py --source-dir "path/to/private/excel-directory"
```
