# 已有结果索引

以下数值引用发布前本机已有的 CSV / JSON，整理为 Markdown；原结果文件未上传，本次未重算指标或重新绘图。每项结果的脚本、函数及输出位置见 [REPRODUCE.md](REPRODUCE.md)。

## v1：留一浓度验证

来源：model_comparison.csv（原输出 `output/results/model_comparison.csv`，未上传）。

| 模型 | 算法 | R² | RMSE | MAE |
|---|---|---:|---:|---:|
| M1 | PLSR，仅 Imax | 0.9511 | 0.3148 | 0.2655 |
| M2 | PLSR，多特征 | 0.9383 | 0.3538 | 0.2846 |
| M3 | SVR，多特征 | 0.9322 | 0.3707 | 0.2542 |
| M4 | XGBoost，多特征 | 0.6938 | 0.7878 | 0.7270 |
| M5 | GPR-Matern，多特征 | 0.8967 | 0.4576 | 0.3549 |
| M6 | RF，多特征 | 0.8284 | 0.5898 | 0.5248 |
| M7 | MLR，多特征 | 0.9399 | 0.3490 | 0.2883 |

M2～M7 每折共用 RFECV 子集。RMSE / MAE 在 lgC 空间计算。置信区间、分浓度 RMSE 见原 CSV。配对 T 检验（原输出 `output/results/ttest_results.txt`，未上传）、Friedman/Nemenyi（原输出 `output/results/friedman_nemenyi.json`，未上传）。

（图片未上传；生成位置与调用函数见复现指南。）

其他图：Spearman 热力图（原输出 `output/eda/spearman_heatmap.png`，未上传）、特征散点图（原输出 `output/eda/scatter_matrix.png`，未上传）、RFECV（原输出 `output/results/rfecv_curve.png`，未上传）、分浓度残差（原输出 `output/results/residual_bar.png`，未上传）、SVR Bootstrap（原输出 `output/results/m3_bootstrap_pi.png`，未上传）。图表边界见 [LIMITATIONS.md](LIMITATIONS.md)。

调用：

```bash
python data_preprocessing.py
python data_analysis.py
python training.py
```

## v2：同浓度随机划分

来源：summary.json（原输出 `output_v2/results/summary.json`，未上传）。已保存 RFECV 选择 `Imax, RiseSlope, FWHM, AUC`。

| 模型 | 算法 | R² | RMSE | MAE |
|---|---|---:|---:|---:|
| M1 | LR，仅 Imax | 0.9751 | 0.2248 | 0.1910 |
| M7 | MLR，4 特征 | 0.9751 | 0.2245 | 0.1914 |
| M2 | PLSR，4 特征 | 0.9751 | 0.2245 | 0.1914 |
| M3 | SVR，4 特征 | 0.9914 | 0.1323 | 0.0938 |
| M6 | RF，4 特征 | 0.9984 | 0.0574 | 0.0130 |

（图片未上传；生成位置与调用函数见复现指南。）

其他图：RFECV（原输出 `output_v2/results/rfecv_curve.png`，未上传）、分浓度残差（原输出 `output_v2/results/residual_bar.png`，未上传）。T 检验只由程序打印终端，原报告中的数值缺少独立检验文件。

调用：

```bash
python training_v2.py
```

## v3：单特征与实际样品

测试集来源：model_comparison.csv（原输出 `output_real/results/model_comparison.csv`，未上传）。

| 模型 | R² | RMSE | MAE |
|---|---:|---:|---:|
| LR | 0.9751 | 0.2248 | 0.1910 |
| SVR | 0.9929 | 0.1200 | 0.0901 |
| RF | 0.9983 | 0.0587 | 0.0118 |
| GPR | 0.9976 | 0.0702 | 0.0320 |

实际样品来源：real_summary.json（原输出 `output_real/results/real_summary.json`，未上传）。下表为平均回收率（%），各组 N=6，RSD 和 lgC MAE 见原 JSON。

| 加标 lgC | LR | SVR | RF | GPR |
|---:|---:|---:|---:|---:|
| -3.0 | 161.6 | 82.6 | 100.0 | 107.6 |
| -2.0 | 149.1 | 219.3 | 301.9 | 263.7 |
| -1.0 | 133.1 | 185.4 | 163.6 | 151.1 |
| 0.3 | 99.2 | 56.8 | 50.1 | 49.6 |

逐样本预测 CSV（原输出 `output_real/results/real_prediction.csv`，未上传）、Friedman/Nemenyi（原输出 `output_real/results/friedman.json`，未上传）。

（图片未上传；生成位置与调用函数见复现指南。）

其他图：测试集散点图（原输出 `output_real/results/prediction_scatter.png`，未上传）、分浓度残差（原输出 `output_real/results/residual_bar.png`，未上传）。

调用：

```bash
python training_real.py
```

此处仅列已保存、可追溯的单特征输出；原报告的多特征实际样品列缺配套复现入口。
