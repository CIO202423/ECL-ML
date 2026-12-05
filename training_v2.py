"""
ECL-ML-Multifeature --- Training v2: Random Train/Test Split
=============================================================
Pipeline:
  1. Stratified 7:3 random split (35 train / 15 test per concentration)
  2. Training set: StandardScaler + RFECV + GridSearchCV (no leakage)
  3. Independent test set evaluation
  4. 5 models: LR-Imax / MLR / PLSR / SVR / RF

Contrast with training.py (LOGO-CV): this script tests interpolation
rather than extrapolation — the test set contains all concentration levels.
"""

import json, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import (
    train_test_split, KFold, GridSearchCV, RandomizedSearchCV
)
from sklearn.feature_selection import RFECV
from sklearn.linear_model import LinearRegression
from sklearn.cross_decomposition import PLSRegression
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")

# ============================================================
# Config
# ============================================================
DATA_DIR = Path(__file__).resolve().parent
INPUT_FILE = DATA_DIR / "data" / "ECL_features.csv"
OUTPUT_DIR = DATA_DIR / "output_v2"
RESULT_DIR = OUTPUT_DIR / "results"
MODEL_DIR = OUTPUT_DIR / "models"
for d in [RESULT_DIR, MODEL_DIR]:
    d.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42
TRAIN_RATIO = 0.7
RFECV_MIN_FEATURES = 2
INNER_CV_SPLITS = 5

FEATURE_COLS = ["Imax", "trise", "tdecay", "tpeak",
                "RiseSlope", "DecaySlope", "FWHM", "AUC"]
TARGET = "lgC"

plt.rcParams.update({"figure.dpi": 150, "savefig.bbox": "tight"})
np.random.seed(RANDOM_SEED)


# ============================================================
# 1. Load & Split
# ============================================================
def load_and_split() -> dict:
    """Load data, stratified 7:3 split per concentration."""
    df = pd.read_csv(INPUT_FILE)
    print(f"[LOAD] {INPUT_FILE.name}: {df.shape[0]} samples, {len(FEATURE_COLS)} features")
    print(f"[DATA]  lgC levels: {sorted(df[TARGET].unique())}, "
          f"{df[TARGET].value_counts().sort_index().to_dict()}")

    X_all = df[FEATURE_COLS].copy()
    y_all = df[TARGET].values

    train_idx, test_idx = [], []
    for conc in sorted(df[TARGET].unique()):
        conc_idx = np.where(df[TARGET].values == conc)[0]
        tr, te = train_test_split(
            conc_idx, train_size=TRAIN_RATIO, random_state=RANDOM_SEED
        )
        train_idx.extend(tr)
        test_idx.extend(te)

    train_idx = np.array(train_idx)
    test_idx = np.array(test_idx)

    print(f"\n[SPLIT] Train: {len(train_idx)} samples "
          f"({len(train_idx)/len(df)*100:.0f}%)")
    print(f"[SPLIT] Test:  {len(test_idx)} samples "
          f"({len(test_idx)/len(df)*100:.0f}%)")

    return {
        "X_train": X_all.iloc[train_idx].reset_index(drop=True),
        "y_train": y_all[train_idx],
        "X_test": X_all.iloc[test_idx].reset_index(drop=True),
        "y_test": y_all[test_idx],
        "train_idx": train_idx,
        "test_idx": test_idx,
    }


# ============================================================
# 2. Feature selection (RFECV) — only on training set
# ============================================================
def run_rfecv(X_train, y_train) -> dict:
    """RFECV with GroupKFold(5) inner CV, XGBoost base estimator."""
    import xgboost as xgb

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)

    cv = KFold(INNER_CV_SPLITS, shuffle=True, random_state=RANDOM_SEED)

    estimator = xgb.XGBRegressor(
        n_estimators=100, max_depth=4, learning_rate=0.1,
        random_state=RANDOM_SEED, verbosity=0
    )
    rfecv = RFECV(
        estimator=estimator, step=1, cv=cv,
        scoring="neg_root_mean_squared_error",
        min_features_to_select=RFECV_MIN_FEATURES, n_jobs=1,
    )
    rfecv.fit(X_scaled, y_train)

    selected = [f for f, m in zip(FEATURE_COLS, rfecv.support_) if m]
    print(f"\n[RFECV] Selected {rfecv.n_features_}/{len(FEATURE_COLS)} features: {selected}")

    # Plot RFECV curve
    n_range = range(len(FEATURE_COLS), RFECV_MIN_FEATURES - 1, -1)
    cv_means = -np.array(rfecv.cv_results_["mean_test_score"])
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(list(n_range), cv_means, "o-", color="#2c7bb6", linewidth=2)
    ax.axvline(rfecv.n_features_, color="red", linestyle="--",
               label=f"Optimal: {rfecv.n_features_} features")
    ax.set_xlabel("Number of Features"); ax.set_ylabel("CV RMSE")
    ax.set_title("RFECV Feature Selection (Training Set Only)")
    ax.legend(); ax.grid(True, alpha=0.3)
    fig.savefig(RESULT_DIR / "rfecv_curve.png")
    plt.close(fig)

    return {"selected": selected, "rfecv": rfecv, "scaler_mean": scaler.mean_,
            "scaler_std": scaler.scale_}


# ============================================================
# 3. Model builders & training
# ============================================================
def train_models(data: dict, rfecv_result: dict) -> dict:
    """Train all 5 models on the training set."""
    X_tr = data["X_train"]
    y_tr = data["y_train"]
    X_te = data["X_test"]
    y_te = data["y_test"]
    selected = rfecv_result["selected"]

    # Apply same scaling to train and test
    scaler = StandardScaler()
    X_tr_scaled = pd.DataFrame(scaler.fit_transform(X_tr), columns=FEATURE_COLS)
    X_te_scaled = pd.DataFrame(scaler.transform(X_te), columns=FEATURE_COLS)

    results = {}
    cv = KFold(3, shuffle=True, random_state=RANDOM_SEED)

    # --- Helper for GridSearch ---
    def _gs(model, param_grid, X):
        return GridSearchCV(
            model, param_grid, cv=cv,
            scoring="neg_root_mean_squared_error", n_jobs=1,
        ).fit(X, y_tr)

    # --- M1: LR (Imax only) ---
    t0 = time.time()
    m1 = LinearRegression()
    m1.fit(X_tr_scaled[["Imax"]], y_tr)
    y_pred = m1.predict(X_te_scaled[["Imax"]])
    results["M1_LR_Imax"] = _package(y_te, y_pred, {"model": "LR", "features": ["Imax"]})
    r = results['M1_LR_Imax']
    print(f"  M1 (LR-Imax):       R2={r['R2']:.4f}  RMSE={r['RMSE']:.4f}  ({time.time()-t0:.1f}s)")

    # --- M7: MLR (multi-feature) ---
    t0 = time.time()
    m7 = LinearRegression()
    m7.fit(X_tr_scaled[selected], y_tr)
    y_pred = m7.predict(X_te_scaled[selected])
    results["M7_MLR"] = _package(y_te, y_pred, {"model": "MLR", "features": selected})
    print(f"  M7 (MLR-multi):     R2={results['M7_MLR']['R2']:.4f}  "
          f"RMSE={results['M7_MLR']['RMSE']:.4f}  ({time.time()-t0:.1f}s)")

    # --- M2: PLSR (multi-feature, tune n_components) ---
    t0 = time.time()
    max_n = min(len(selected), 10)
    m2 = _gs(
        Pipeline([("plsr", PLSRegression())]),
        {"plsr__n_components": list(range(1, max_n + 1))},
        X_tr_scaled[selected]
    )
    y_pred = m2.predict(X_te_scaled[selected]).ravel()
    results["M2_PLSR"] = _package(y_te, y_pred, {
        "model": "PLSR", "features": selected, "best_params": m2.best_params_
    })
    print(f"  M2 (PLSR-multi):    R2={results['M2_PLSR']['R2']:.4f}  "
          f"RMSE={results['M2_PLSR']['RMSE']:.4f}  ({time.time()-t0:.1f}s)")

    # --- M3: SVR (multi-feature, tune C & gamma) ---
    t0 = time.time()
    from scipy.stats import loguniform
    m3 = RandomizedSearchCV(
        Pipeline([("svr", SVR(kernel="rbf"))]),
        {"svr__C": loguniform(1e-2, 1e2), "svr__gamma": loguniform(1e-3, 1e0)},
        n_iter=20, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=1,
        random_state=RANDOM_SEED,
    ).fit(X_tr_scaled[selected], y_tr)
    y_pred = m3.predict(X_te_scaled[selected])
    results["M3_SVR"] = _package(y_te, y_pred, {
        "model": "SVR", "features": selected, "best_params": m3.best_params_
    })
    print(f"  M3 (SVR-multi):     R2={results['M3_SVR']['R2']:.4f}  "
          f"RMSE={results['M3_SVR']['RMSE']:.4f}  ({time.time()-t0:.1f}s)")

    # --- M6: RF (multi-feature, tune depth & min_samples_leaf) ---
    t0 = time.time()
    m6 = _gs(
        Pipeline([("rf", RandomForestRegressor(
            n_estimators=200, random_state=RANDOM_SEED
        ))]),
        {"rf__max_depth": [3, 5, 8, None],
         "rf__min_samples_leaf": [1, 3, 5]},
        X_tr_scaled[selected]
    )
    y_pred = m6.predict(X_te_scaled[selected])
    results["M6_RF"] = _package(y_te, y_pred, {
        "model": "RF", "features": selected, "best_params": m6.best_params_
    })
    print(f"  M6 (RF-multi):      R2={results['M6_RF']['R2']:.4f}  "
          f"RMSE={results['M6_RF']['RMSE']:.4f}  ({time.time()-t0:.1f}s)")

    # Save
    joblib.dump(results, MODEL_DIR / "results.joblib")
    joblib.dump(rfecv_result, MODEL_DIR / "rfecv_result.joblib")
    return results


def _package(y_true, y_pred, meta: dict) -> dict:
    return {
        "y_true": y_true,
        "y_pred": y_pred,
        "residuals": y_true - y_pred,
        "R2": r2_score(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "MAE": mean_absolute_error(y_true, y_pred),
        "meta": meta,
    }


# ============================================================
# 4. Evaluation & Visualization
# ============================================================
def evaluate(results: dict):
    """Print summary table and save JSON."""
    print(f"\n{'='*60}")
    print(f"Test Set Evaluation ({len(results['M1_LR_Imax']['y_true'])} samples)")
    print(f"{'='*60}")
    print(f"{'Model':<20s} {'Features':>6s} {'R2':>8s} {'RMSE':>8s} {'MAE':>8s}")
    print("-" * 58)

    summary = []
    for name in ["M1_LR_Imax", "M7_MLR", "M2_PLSR", "M3_SVR", "M6_RF"]:
        r = results[name]
        nf = len(r["meta"]["features"])
        print(f"{name:<20s} {nf:>6d} {r['R2']:8.4f} {r['RMSE']:8.4f} {r['MAE']:8.4f}")
        summary.append({
            "model": name,
            "algorithm": r["meta"]["model"],
            "n_features": nf,
            "features": r["meta"]["features"],
            "R2": round(r["R2"], 4),
            "RMSE": round(r["RMSE"], 4),
            "MAE": round(r["MAE"], 4),
            **({} if "best_params" not in r["meta"]
               else {"best_params": str(r["meta"]["best_params"])}),
        })

    with open(RESULT_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # Paired T: M1 vs others
    print(f"\n{'='*60}")
    print("Paired T-test (on absolute residuals, test set)")
    print(f"{'='*60}")
    r1 = np.abs(results["M1_LR_Imax"]["residuals"])
    for name in ["M7_MLR", "M2_PLSR", "M3_SVR", "M6_RF"]:
        r2 = np.abs(results[name]["residuals"])
        t, p = stats.ttest_rel(r1, r2)
        sig = "***" if p < 0.05 else "n.s."
        print(f"  M1 vs {name:<12s}: t={t:+.4f}, p={p:.6f}  {sig}")
        print(f"    M1 MAE={r1.mean():.4f}, {name} MAE={r2.mean():.4f}")

    # Paired T: MLR vs PLSR
    r_mlr = np.abs(results["M7_MLR"]["residuals"])
    r_plsr = np.abs(results["M2_PLSR"]["residuals"])
    t, p = stats.ttest_rel(r_mlr, r_plsr)
    sig = "***" if p < 0.05 else "n.s."
    print(f"  M7 vs M2 (MLR vs PLSR):   t={t:+.4f}, p={p:.6f}  {sig}")

    return summary


def plot_scatter(results: dict):
    """2×3 prediction scatter for all 5 models."""
    models = [
        ("M1_LR_Imax", "M1: LR (Imax only)", "#E74C3C", "o"),
        ("M7_MLR", "M7: MLR (multi)", "#F39C12", "D"),
        ("M2_PLSR", "M2: PLSR (multi)", "#9B59B6", "s"),
        ("M3_SVR", "M3: SVR (multi)", "#3498DB", "P"),
        ("M6_RF", "M6: RF (multi)", "#2ECC71", "^"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes = axes.flatten()
    for ax, (name, label, color, marker) in zip(axes, models):
        r = results[name]
        ax.scatter(r["y_true"], r["y_pred"], c=color, alpha=0.7,
                   edgecolors="k", linewidth=0.3, s=35, marker=marker)
        lims = [min(r["y_true"]) - 0.5, max(r["y_true"]) + 0.5]
        ax.plot(lims, lims, "k--", linewidth=1, alpha=0.6, label="y=x")
        ax.set_xlim(lims); ax.set_ylim(lims)
        ax.set_xlabel("True lgC"); ax.set_ylabel("Predicted lgC")
        ax.set_title(f"{label}\nR2={r['R2']:.4f}  RMSE={r['RMSE']:.4f}")
        ax.legend(fontsize=7); ax.grid(True, alpha=0.3); ax.set_aspect("equal")
    axes[5].set_visible(False)
    fig.suptitle("Prediction Scatter: Random 7:3 Split (Interpolation Setting)",
                 fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(RESULT_DIR / "prediction_scatter.png")
    plt.close(fig)
    print("\n[Fig] prediction_scatter.png")


def plot_residual_bar(results: dict):
    """Per-concentration MAE bar chart for all 5 models."""
    models_plot = [
        ("M1_LR_Imax", "#E74C3C"),
        ("M7_MLR", "#F39C12"),
        ("M2_PLSR", "#9B59B6"),
        ("M3_SVR", "#3498DB"),
        ("M6_RF", "#2ECC71"),
    ]
    y_true = results["M1_LR_Imax"]["y_true"]
    concs = sorted(np.unique(y_true))

    x = np.arange(len(concs))
    width = 0.15
    fig, ax = plt.subplots(figsize=(14, 6))

    for i, (name, color) in enumerate(models_plot):
        r = results[name]
        means, stds = [], []
        for c in concs:
            mask = np.abs(r["y_true"] - c) < 0.01
            ae = np.abs(r["residuals"][mask])
            means.append(ae.mean())
            stds.append(ae.std())
        offset = (i - 2) * width
        ax.bar(x + offset, means, width, yerr=stds,
               label=name, color=color, alpha=0.85,
               edgecolor="k", linewidth=0.5, capsize=2)

    ax.set_xlabel("lgC"); ax.set_ylabel("Mean Absolute Error")
    ax.set_title("Per-Concentration Residuals (Random 7:3 Split)")
    ax.set_xticks(x); ax.set_xticklabels([str(c) for c in concs])
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(RESULT_DIR / "residual_bar.png")
    plt.close(fig)
    print("[Fig] residual_bar.png")


# ============================================================
# Main
# ============================================================
def main():
    print("=" * 60)
    print("ECL-ML v2: Random Train/Test Split Pipeline")
    print("=" * 60)

    data = load_and_split()
    rfecv_result = run_rfecv(data["X_train"], data["y_train"])
    results = train_models(data, rfecv_result)
    evaluate(results)
    plot_scatter(results)
    plot_residual_bar(results)

    print(f"\n{'='*60}")
    print(f"Done. Output: {OUTPUT_DIR}")
    print(f"  selected_features: {rfecv_result['selected']}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
