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
| 10 | Spiked lgC |
| 11 | Matrix |

The matrices are peanut oil and milk. Each matrix has three replicates at each of four concentrations.

| Spiked lgC | Concentration, ng/mL | Concentration, pg/mL |
|---:|---:|---:|
| -2.823 | 0.001503142 | 1.503142 |
| -1.823 | 0.015031420 | 15.031420 |
| -0.823 | 0.150314197 | 150.314197 |
| 0.176 | 1.499684836 | 1499.684836 |

## Calculations

    C_ngmL = 10 ** lgC
    C_pgmL = C_ngmL * 1000
    Recovery_pct = 100 * predicted_C_ngmL / spiked_C_ngmL
    Recovery_RSD_pct = 100 * sample_SD(recovery) / abs(mean(recovery))
    Signal_RSD_pct = 100 * sample_SD(Imax) / abs(mean(Imax))

Sample standard deviations use ddof=1. The two RSD values describe different quantities: recovery and measured Imax.

The script uses 0.000453 ng/mL as the traditional-method LOD reference and writes the corresponding status columns in the real-sample prediction table.

## Result row mapping

Rows in real_prediction_comparison.csv follow Sheet1 order. Use the Sample column from the input workbook when assigning sample identifiers. The result table includes Imax, matrix and spiked concentration for matching rows.
