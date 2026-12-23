# Data guide

## Standard samples

File: [ECL_features.xlsx](../ECL_features.xlsx), worksheet Features.

The table contains 400 rows: 50 replicates at each of eight lgC levels.

| Column | Field |
|---|---|
| 1 | Imax |
| 2 | trise |
| 3 | tdecay |
| 4 | tpeak |
| 5 | RiseSlope |
| 6 | DecaySlope |
| 7 | FWHM |
| 8 | AUC |
| 9 | lgC |

Concentration levels: -3, -2, -1.3, -1, -0.3, 0, 1 and 1.6.

The script splits each concentration group into 35 training rows and 15 test rows.

## Real samples

File: [ECL feature-real.xlsx](../ECL%20feature-real.xlsx), worksheet Sheet1.

The table contains 24 rows, identified by Sample values Count1 through Count24.

| Columns | Contents |
|---|---|
| 1 | Sample identifier |
| 2-9 | The eight ECL features, in the order listed above |
| 10 | Spiked_pgmL_actual, actual spiked concentration in pg/mL |
| 11 | Spiked lgC, log10 of the spiked concentration in ng/mL |
| 12 | Matrix |

The matrices are peanut oil and milk. Each matrix has three replicates at each of four concentrations.

| Spiked lgC | Concentration, ng/mL | Concentration, pg/mL |
|---:|---:|---:|
| -2.823909 | 0.0015 | 1.5 |
| -1.823909 | 0.015 | 15 |
| -0.823909 | 0.15 | 150 |
| 0.176091 | 1.5 | 1500 |

## Calculations

    predicted_C_pgmL = 10 ** predicted_lgC * 1000
    Recovery_pct = 100 * predicted_C_pgmL / Spiked_pgmL_actual
    Recovery_RSD_pct = 100 * sample_SD(recovery) / abs(mean(recovery))
    Signal_RSD_pct = 100 * sample_SD(Imax) / abs(mean(Imax))

Real-sample recovery and concentration grouping use the spreadsheet’s actual spiked concentration. Calculations use the full prediction precision, with rounding applied only for display.

Sample standard deviations use ddof=1. The two RSD values describe different quantities: recovery and measured Imax.

The script uses 0.000453 ng/mL as the traditional-method LOD reference and writes the corresponding status columns in the real-sample prediction table.

## Result row mapping

Rows in real_prediction_comparison.csv follow Sheet1 order. Use the Sample column from the input workbook when assigning sample identifiers. The result table includes Imax, matrix and spiked concentration for matching rows.
