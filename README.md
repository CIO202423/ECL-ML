# ECL-ML

Predict concentration from electrochemiluminescence (ECL) kinetic features. The workflow compares Imax-only models with models using RFECV-selected features.

## Files

| File or directory | Contents |
|---|---|
| [training-real2.py](training-real2.py) | Training, feature selection, evaluation, real-sample prediction and exports |
| [ECL_features.xlsx](ECL_features.xlsx) | Standard samples: 400 rows, Features worksheet |
| [ECL feature-real.xlsx](ECL%20feature-real.xlsx) | Updated real samples: 24 rows, Sheet1 worksheet |
| [output_comparison/results/](output_comparison/results/) | Prediction workbooks, CSV tables, figures and feature-selection records |
| [output_comparison/models/comparison_models.joblib](output_comparison/models/comparison_models.joblib) | Fitted models, scalers, RFECV selector and evaluation results |

## Setup

Use Python 3.10 or newer. Run commands from the repository root.

    git clone https://github.com/CIO202423/ECL-ML.git
    cd ECL-ML
    python -m venv .venv

Windows:

    .venv\Scripts\python -m pip install -r requirements.txt
    .venv\Scripts\python training-real2.py

Linux and macOS:

    .venv/bin/python -m pip install -r requirements.txt
    .venv/bin/python training-real2.py

## Workflow

1. Split the standard samples by concentration into 280 training and 120 test rows, using random seed 42.
2. Select features on the training set with XGBoost-based RFECV and five-fold cross-validation.
3. Fit LR, SVR, RF and GPR models for both feature sets.
4. Evaluate the models on the test set and calculate Friedman statistics.
5. Predict the 24 real samples and summarize recovery by concentration and matrix.
6. Write tables, figures and fitted models to output_comparison.

A run updates the files in output_comparison. The repository also includes the supplied run outputs.

## Plotting and data

- [Data layout and units](docs/DATA.md)
- [Importing the result tables into Origin](docs/ORIGIN.md)

## Use the fitted Imax model

Run this Python example from the repository root:

    import joblib
    import numpy as np
    import pandas as pd

    bundle = joblib.load("output_comparison/models/comparison_models.joblib")
    samples = pd.read_excel("ECL feature-real.xlsx", sheet_name="Sheet1")
    X = bundle["single_scaler"].transform(samples[["Imax"]].to_numpy())
    predicted_lgC = bundle["single_models"]["RF"]["model"].predict(X).ravel()
    predicted_pgmL = np.power(10.0, predicted_lgC) * 1000
    print(predicted_pgmL)
