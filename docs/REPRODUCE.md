# 每项结果如何调用代码

**本次仅发布 CSV、代码和 Markdown，未重新运行实验。图片、历史 JSON/TXT 和原 Excel 均未上传。** 下表列出当前代码会生成的文件，结果数值摘要见 [RESULTS.md](RESULTS.md)，方法边界见 [LIMITATIONS.md](LIMITATIONS.md)。

以下命令均在仓库根目录、安装 requirements.txt 后执行。各脚本使用自身目录定位 CSV。

## 1. v1：留一浓度验证

输入：[ECL_features_Pearson.csv](../data/ECL_features_Pearson.csv)，408 行，8 组 × 51。

```bash
python data_preprocessing.py
python data_analysis.py
python training.py
```

等价入口：`python run_experiments.py --experiment v1`。

### 预处理

`data_preprocessing.py` 的 main() 顺序调用 load_data()、engineer_features()、validate_data()、save_processed_data()，输出 `data/processed_data.csv`。

| 派生特征 | 计算式 |
|---|---|
| PeakSharpness | Imax / FWHM |
| Symmetry | trise / tdecay |
| SlopeRatio | RiseSlope / abs(DecaySlope) |
| AUC_normalized | AUC / Imax |
| log_Imax | ln(Imax)，自然对数 |

派生后共 14 列：13 个特征 + lgC。**当前 EDA 和训练仍只使用原始 8 个特征。** 仓库已附既有预处理 CSV。

### EDA

前提是已有 `data/processed_data.csv`，运行 `python data_analysis.py`：

| 结果 | 生成函数 | 输出文件 |
|---|---|---|
| Spearman 热力图 | plot_spearman_heatmap() | `output/eda/spearman_heatmap.png` |
| 8 特征与 lgC 散点图 | plot_scatter_matrix() | `output/eda/scatter_matrix.png` |

EDA 仅观察，不剔除特征。

### 模型、统计与图表

运行 `python training.py`。nested_logo_cv() 外层留一完整浓度组，循环 8 次；run_rfecv() 在其余 7 个浓度中以 XGBoost + 内层 LOGO 筛特征。M1 只用 Imax；M2～M7 共用各折所选特征。

| 结果 | 当前生成函数 | 输出文件 |
|---|---|---|
| 7 模型 R² / RMSE / MAE、Bootstrap CI、分浓度 RMSE | evaluate_all_models() | `output/results/model_comparison.csv` 与同名 `.json` |
| 配对 T：M1–M3、M1–M4、M1–M7、M2–M7 | run_statistical_tests() | `output/results/ttest_results.txt` |
| Friedman/Nemenyi、平均秩、显著差异组合 | run_statistical_tests() | `output/results/friedman_nemenyi.json` |
| 8 折 RFECV 曲线 | plot_rfecv_curve() | `output/results/rfecv_curve.png` |
| M1/M3/M7/M6 预测散点图 | plot_prediction_scatter() | `output/results/prediction_scatter.png` |
| 各浓度残差 | plot_residual_bar() | `output/results/residual_bar.png` |
| SVR Bootstrap 区间 | bootstrap_predictions_svr() + plot_m3_confidence() | `output/results/m3_bootstrap_pi.png` |
| 每折 RFECV 对象 | run_rfecv() | `output/models/rfecv_fold1.joblib` 至 `rfecv_fold8.joblib` |
| 特征历史、RFECV 分数 | nested_logo_cv() | `output/models/rfecv_history.joblib`、`rfecv_cv_errors.joblib` |
| 逐样本预测、残差、参数和区间 | nested_logo_cv() | `output/models/all_results.joblib` |
| 训练日志 | logging | `output/training.log` |

all_results.joblib 不是完整的已训练回归模型；v1 无独立新样本预测入口。PLSR 内层 CV 及图表限制见 [LIMITATIONS.md](LIMITATIONS.md)。

## 2. v2：同浓度随机 7:3 划分

输入：[ECL_features.csv](../data/ECL_features.csv)，400 行，每浓度 50 行，随机 35:15，合计 280:120，种子 42。无需运行 v1。

```bash
python training_v2.py
```

等价入口：`python run_experiments.py --experiment v2`。

load_and_split() → run_rfecv() → train_models() → evaluate() → 绘图。RFECV 使用普通打乱 5 折，模型调参使用普通打乱 3 折。比较 M1（LR-Imax）、M7（MLR）、M2（PLSR）、M3（SVR）、M6（RF）。

| 结果 | 当前生成函数 | 输出文件 |
|---|---|---|
| 5 模型指标、特征和参数 | evaluate() | `output_v2/results/summary.json` |
| 配对 T 检验 | evaluate() | **只打印终端，没有独立文件** |
| RFECV 曲线 | run_rfecv() | `output_v2/results/rfecv_curve.png` |
| 5 模型预测散点图 | plot_scatter() | `output_v2/results/prediction_scatter.png` |
| 各浓度残差 | plot_residual_bar() | `output_v2/results/residual_bar.png` |
| 预测及 RFECV 对象 | train_models() | `output_v2/models/results.joblib`、`rfecv_result.joblib` |

results.joblib 保存预测与指标，不保存全部回归模型。测试集各浓度均已在训练集中出现。

## 3. real / v3：单特征与实际样品

输入：400 行 [ECL_features.csv](../data/ECL_features.csv) + 24 行 [ECL_feature_real.csv](../data/ECL_feature_real.csv)。标准品每浓度 35:15 划分，实际样品 4 个加标浓度 × 6 次重复。无需运行其他实验。

```bash
python training_real.py
```

等价入口：`python run_experiments.py --experiment real`。

load_and_split() → train_models() → evaluate_on_test() → friedman_test() → predict_real_samples() → 绘图。**仅用 Imax**，比较 LR、SVR、RF、GPR。按测试集 R² 标记最优模型，但四个模型都预测实际样品；未在全部 400 行上重训。

| 结果 | 当前生成函数 | 输出文件 |
|---|---|---|
| 测试集指标与参数 | evaluate_on_test() + main() | `output_real/results/model_comparison.csv` |
| Friedman/Nemenyi | friedman_test() | `output_real/results/friedman.json` |
| 24 样品四模型预测、回收率、绝对误差 | predict_real_samples() | `output_real/results/real_prediction.csv` |
| 分浓度 N、平均回收率、RSD、MAE | predict_real_samples() | `output_real/results/real_summary.json` |
| 预测散点图 | plot_scatter() | `output_real/results/prediction_scatter.png` |
| 分浓度残差 | plot_residual_bar() | `output_real/results/residual_bar.png` |
| 实际样品回收率图 | plot_recovery() | `output_real/results/real_recovery.png` |
| 四模型、标准化器、测试结果、最优模型名 | main() | `output_real/models/all.joblib` |

```text
Recovery (%) = 10 ** 预测lgC / 10 ** 加标lgC × 100
RSD (%) = 同浓度各重复回收率的样本标准差(ddof=1) / 平均回收率 × 100
MAE = mean(abs(预测lgC - 加标lgC))
```

原报告里的多特征实际样品对照缺少代码及原始预测输出，不属于本脚本可生成的结果。

## 4. 不训练模型的检查

```bash
python tools/verify_project.py
python run_experiments.py --list
```

以上均不启动训练。原 Excel 不在仓库中；如自行持有，可选择：

```bash
python tools/export_datasets.py --source-dir "path/to/private/excel-directory"
python tools/verify_project.py --source-dir "path/to/private/excel-directory"
```

原项目的 gpr_confidence.png、单数 ttest_result.txt 和 calibration_curves.png 缺少当前生成入口，未上传，也不声称当前命令能生成。
