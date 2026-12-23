"""
ECL-ML-Multifeature --- Single vs Multi Feature Comparison with RFECV
=====================================================================
Parallel comparison of Single Feature (Imax) vs Multi Feature (RFECV selected):
  1. Training set (280 samples): RFECV feature selection + Correlation heatmap
  2. Test set (120 samples): Train 4 models + Evaluate + Friedman test
  3. Real samples (24 samples): Predict with both approaches
"""

import json, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import friedmanchisquare

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import (
    train_test_split, KFold, GridSearchCV, RandomizedSearchCV
)
from sklearn.feature_selection import RFECV
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")

def calc_recovery_rsd(recovery_values):
    """RSD of recovery (%) = SD / |mean| * 100. Returns np.nan if n < 2 or mean == 0."""
    rec = np.asarray(recovery_values, dtype=float)
    rec = rec[~np.isnan(rec)]
    if len(rec) < 2:
        return np.nan
    rec_mean = rec.mean()
    if rec_mean == 0:
        return np.nan
    return rec.std(ddof=1) / abs(rec_mean) * 100


def calc_signal_rsd(signal_values):
    """RSD of signal (e.g., Imax) = SD / |mean| * 100. Returns np.nan if n < 2 or mean == 0."""
    sig = np.asarray(signal_values, dtype=float)
    sig = sig[~np.isnan(sig)]
    if len(sig) < 2:
        return np.nan
    sig_mean = sig.mean()
    if sig_mean == 0:
        return np.nan
    return sig.std(ddof=1) / abs(sig_mean) * 100

# ============================================================
# Config
# ============================================================
DATA_DIR = Path(__file__).resolve().parent
TRAIN_FILE = DATA_DIR / "ECL_features.xlsx"
REAL_FILE = DATA_DIR / "ECL feature-real.xlsx"
OUTPUT_DIR = DATA_DIR / "output_comparison"
RESULT_DIR = OUTPUT_DIR / "results"
MODEL_DIR = OUTPUT_DIR / "models"
for d in [RESULT_DIR, MODEL_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Original 8 ECL kinetics features
FEATURE_COLS = ["Imax", "trise", "tdecay", "tpeak", "RiseSlope", "DecaySlope", "FWHM", "AUC"]
TARGET = "lgC"
ACTUAL_SPIKED_COL = "Spiked_pgmL_actual"
RANDOM_SEED = 42
TRAIN_RATIO = 0.7  # 70% training = 280 samples, 30% test = 120 samples

# RFECV settings
RFECV_MIN_FEATURES = 2
RFECV_STEP = 1

plt.rcParams.update({"figure.dpi": 150, "savefig.bbox": "tight"})
np.random.seed(RANDOM_SEED)


# ============================================================
# 1. Load & Split (Stratified by concentration)
# ============================================================
def load_and_split():
    df = pd.read_excel(TRAIN_FILE, sheet_name="Features")
    print(f"[LOAD] {TRAIN_FILE.name}: {df.shape[0]} samples")
    print(f"[FEATURES] Available: {[c for c in FEATURE_COLS if c in df.columns]}")

    feature_cols = [c for c in FEATURE_COLS if c in df.columns]
    X_all = df[feature_cols].values
    y_all = df[TARGET].values

    train_idx, test_idx = [], []
    for conc in sorted(df[TARGET].unique()):
        conc_idx = np.where(df[TARGET].values == conc)[0]
        tr, te = train_test_split(conc_idx, train_size=TRAIN_RATIO, random_state=RANDOM_SEED)
        train_idx.extend(tr)
        test_idx.extend(te)

    X_tr = X_all[train_idx]
    y_tr = y_all[train_idx]
    X_te = X_all[test_idx]
    y_te = y_all[test_idx]

    print(f"[SPLIT] Train: {len(y_tr)} samples, Test: {len(y_te)} samples")
    print(f"[FEATURES] Using {len(feature_cols)} features: {feature_cols}")

    return X_tr, y_tr, X_te, y_te, feature_cols, df



# ============================================================
# 2. RFECV Feature Selection on Training Set
# ============================================================
def run_rfecv_on_training(X_tr, y_tr, feature_cols):
    """Run RFECV on the training set using unscaled features."""
    print(f"\n[RFECV] Starting feature selection on training set ({len(y_tr)} samples)...")

    import xgboost as xgb

    estimator = xgb.XGBRegressor(
        objective="reg:squarederror",
        n_estimators=100,
        random_state=RANDOM_SEED,
        verbosity=0
    )

    cv = KFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_SEED
    )

    rfecv = RFECV(
        estimator=estimator,
        step=RFECV_STEP,
        cv=cv,
        scoring="neg_root_mean_squared_error",
        min_features_to_select=RFECV_MIN_FEATURES,
        n_jobs=1
    )

    # XGBoost is tree-based; scaling is not required for this selector.
    # RFECV now receives the raw training features.
    rfecv.fit(X_tr, y_tr)

    selected_mask = rfecv.support_
    selected_features = [
        feature for feature, selected in zip(feature_cols, selected_mask)
        if selected
    ]
    n_selected = rfecv.n_features_

    print(f"[RFECV] Selected {n_selected} features: {selected_features}")

    rfecv_results = {
        "selected_features": selected_features,
        "support_mask": [bool(m) for m in selected_mask],
        "ranking": [int(r) for r in rfecv.ranking_],
        "n_features": int(n_selected),
        "cv_results": {
            "n_features": [
                int(n) for n in rfecv.cv_results_["n_features"]
            ],
            "mean_test_score": [
                float(s) for s in rfecv.cv_results_["mean_test_score"]
            ],
            "std_test_score": [
                float(s) for s in rfecv.cv_results_["std_test_score"]
            ]
        }
    }

    with open(RESULT_DIR / "rfecv_results.json", "w") as f:
        json.dump(rfecv_results, f, indent=2)

    return rfecv, selected_features, selected_mask


# ============================================================
# 3. Rank Correlation Heatmap (Training Set)
# ============================================================
def plot_correlation_heatmap(X_tr, feature_cols, y_tr):
    """Plot rank correlation heatmap of features and target on training set."""
    print(f"\n[Heatmap] Generating rank correlation matrix on training set ({len(y_tr)} samples)...")

    data = np.column_stack([X_tr, y_tr])
    all_cols = feature_cols + [TARGET]

    corr_matrix = np.zeros((len(all_cols), len(all_cols)))
    for i in range(len(all_cols)):
        for j in range(len(all_cols)):
            corr_matrix[i, j], _ = stats.spearmanr(data[:, i], data[:, j])

    fig, ax = plt.subplots(figsize=(12, 10))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))

    sns.heatmap(
        corr_matrix,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        center=0,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
        xticklabels=all_cols,
        yticklabels=all_cols,
        ax=ax
    )

    ax.set_title(f"Spearman Rank Correlation Matrix\n(Training Set, n={len(y_tr)})",
                 fontsize=14, fontweight="bold")

    plt.tight_layout()
    fig.savefig(RESULT_DIR / "correlation_heatmap.png")
    plt.close(fig)
    print(f"[Heatmap] Saved to {RESULT_DIR / 'correlation_heatmap.png'}")

    corr_df = pd.DataFrame(corr_matrix, index=all_cols, columns=all_cols)
    corr_df.to_csv(RESULT_DIR / "correlation_matrix.csv")

    target_corrs = corr_df[TARGET].drop(TARGET).sort_values(key=abs, ascending=False)
    print("\n[Top correlations with target]:")
    for feat, corr in target_corrs.items():
        print(f"  {feat}: {corr:.4f}")

    return corr_df


# ============================================================
# 4. RFECV Curve Plot
# ============================================================
def plot_rfecv_curve(rfecv, n_features_total):
    """Plot RFECV cross-validation scores vs number of features."""
    fig, ax = plt.subplots(figsize=(10, 6))

    n_features = rfecv.cv_results_["n_features"]
    mean_scores = -rfecv.cv_results_["mean_test_score"]
    std_scores = rfecv.cv_results_["std_test_score"]

    ax.errorbar(
        n_features,
        mean_scores,
        yerr=std_scores,
        marker="o",
        capsize=5,
        capthick=1.5,
        elinewidth=1.5,
        markersize=8,
        color="#2E86C1",
        linewidth=2,
        label="CV RMSE"
    )

    best_idx = np.argmin(mean_scores)
    ax.scatter(
        n_features[best_idx],
        mean_scores[best_idx],
        color="red",
        s=100,
        zorder=5,
        edgecolors="black",
        linewidth=1.5,
        label=f"Optimal: {n_features[best_idx]} features"
    )

    ax.set_xlabel("Number of Features Selected", fontsize=12)
    ax.set_ylabel("Cross-Validation RMSE (Mean ± SD)", fontsize=12)
    ax.set_title("RFECV: Feature Selection Performance on Training Set", fontsize=14)
    ax.set_xticks(range(RFECV_MIN_FEATURES, n_features_total + 1))
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(RESULT_DIR / "rfecv_curve.png")
    plt.close(fig)
    print(f"[RFECV Curve] Saved to {RESULT_DIR / 'rfecv_curve.png'}")


# ============================================================
# 5. Feature Selection Summary
# ============================================================
def plot_feature_importance_rfecv(rfecv, feature_cols, selected_mask):
    """Plot RFECV feature ranking and selected features."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    ranking = rfecv.ranking_
    sorted_idx = np.argsort(ranking)
    sorted_features = [feature_cols[i] for i in sorted_idx]
    sorted_ranking = ranking[sorted_idx]

    colors = ['#2ECC71' if r == 1 else '#E74C3C' for r in sorted_ranking]
    ax1.barh(range(len(sorted_features)), sorted_ranking, color=colors, alpha=0.8)
    ax1.set_yticks(range(len(sorted_features)))
    ax1.set_yticklabels(sorted_features)
    ax1.set_xlabel("RFECV Ranking (1 = selected)")
    ax1.set_title("Feature Ranking by RFECV")
    ax1.axvline(x=1.5, color='black', linestyle='--', alpha=0.5)

    support = selected_mask
    selected_features = [f for f, m in zip(feature_cols, support) if m]
    not_selected = [f for f, m in zip(feature_cols, support) if not m]

    ax2.barh(range(len(selected_features)), [1] * len(selected_features),
             color='#2ECC71', alpha=0.8, label='Selected')
    ax2.barh(range(len(selected_features), len(selected_features) + len(not_selected)),
             [1] * len(not_selected), color='#E74C3C', alpha=0.8, label='Not Selected')

    all_features = selected_features + not_selected
    ax2.set_yticks(range(len(all_features)))
    ax2.set_yticklabels(all_features)
    ax2.set_xlabel("Feature Selection Status")
    ax2.set_title(f"Selected Features: {len(selected_features)}/{len(feature_cols)}")
    ax2.legend()

    plt.tight_layout()
    fig.savefig(RESULT_DIR / "feature_selection_summary.png")
    plt.close(fig)
    print("[Fig] feature_selection_summary.png")


# ============================================================
# 6. Train Models on Test Set (120 samples)
# ============================================================
def train_models_on_test(X_tr, y_tr, X_te, y_te, selected_mask, feature_cols):
    """
    Train models on test set (120 samples) using selected features.
    Also train single-feature (Imax) models for comparison.
    """
    print(f"\n[Training] Training models on test set ({len(y_te)} samples)...")

    imax_idx = feature_cols.index("Imax") if "Imax" in feature_cols else 0

    # ===== Multi-Feature Models (RFECV selected) =====
    X_tr_multi = X_tr[:, selected_mask]
    X_te_multi = X_te[:, selected_mask]

    scaler_multi = StandardScaler()
    X_tr_multi_scaled = scaler_multi.fit_transform(X_tr_multi)
    X_te_multi_scaled = scaler_multi.transform(X_te_multi)

    cv = KFold(5, shuffle=True, random_state=RANDOM_SEED)

    multi_models = {}
    print(f"\n[Multi-Feature] Training with {X_tr_multi.shape[1]} features...")

    lr = LinearRegression().fit(X_tr_multi_scaled, y_tr)
    multi_models["LR"] = {"model": lr, "params": "OLS"}

    from scipy.stats import loguniform
    svr = RandomizedSearchCV(
        SVR(kernel="rbf"),
        {"C": loguniform(1e-2, 1e2), "gamma": loguniform(1e-3, 1e0)},
        n_iter=30, cv=cv, scoring="neg_root_mean_squared_error",
        random_state=RANDOM_SEED
    ).fit(X_tr_multi_scaled, y_tr)
    multi_models["SVR"] = {"model": svr.best_estimator_, "params": svr.best_params_}

    rf = GridSearchCV(
        RandomForestRegressor(n_estimators=200, random_state=RANDOM_SEED),
        {"max_depth": [3, 5, 8, None], "min_samples_leaf": [1, 3, 5]},
        cv=cv, scoring="neg_root_mean_squared_error"
    ).fit(X_tr_multi_scaled, y_tr)
    multi_models["RF"] = {"model": rf.best_estimator_, "params": rf.best_params_}

    kernel = RBF(length_scale=1.0, length_scale_bounds=(1e-2, 1e2)) + WhiteKernel(noise_level=0.5,
                                                                                  noise_level_bounds=(1e-4, 1e1))
    gpr = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=5, random_state=RANDOM_SEED).fit(
        X_tr_multi_scaled, y_tr)
    multi_models["GPR"] = {"model": gpr, "params": f"kernel={gpr.kernel_}"}

    # ===== Single-Feature Models (Imax only) =====
    X_tr_single = X_tr[:, imax_idx].reshape(-1, 1)
    X_te_single = X_te[:, imax_idx].reshape(-1, 1)

    scaler_single = StandardScaler()
    X_tr_single_scaled = scaler_single.fit_transform(X_tr_single)
    X_te_single_scaled = scaler_single.transform(X_te_single)

    single_models = {}
    print(f"\n[Single-Feature] Training with Imax only...")

    lr_s = LinearRegression().fit(X_tr_single_scaled, y_tr)
    single_models["LR"] = {"model": lr_s, "params": "OLS"}

    svr_s = RandomizedSearchCV(
        SVR(kernel="rbf"),
        {"C": loguniform(1e-2, 1e2), "gamma": loguniform(1e-3, 1e0)},
        n_iter=30, cv=cv, scoring="neg_root_mean_squared_error",
        random_state=RANDOM_SEED
    ).fit(X_tr_single_scaled, y_tr)
    single_models["SVR"] = {"model": svr_s.best_estimator_, "params": svr_s.best_params_}

    rf_s = GridSearchCV(
        RandomForestRegressor(n_estimators=200, random_state=RANDOM_SEED),
        {"max_depth": [3, 5, 8, None], "min_samples_leaf": [1, 3, 5]},
        cv=cv, scoring="neg_root_mean_squared_error"
    ).fit(X_tr_single_scaled, y_tr)
    single_models["RF"] = {"model": rf_s.best_estimator_, "params": rf_s.best_params_}

    kernel_s = RBF(length_scale=1.0, length_scale_bounds=(1e-2, 1e2)) + WhiteKernel(noise_level=0.5,
                                                                                    noise_level_bounds=(1e-4, 1e1))
    gpr_s = GaussianProcessRegressor(kernel=kernel_s, n_restarts_optimizer=5, random_state=RANDOM_SEED).fit(
        X_tr_single_scaled, y_tr)
    single_models["GPR"] = {"model": gpr_s, "params": f"kernel={gpr_s.kernel_}"}

    return multi_models, scaler_multi, single_models, scaler_single, imax_idx


# ============================================================
# 7. Evaluate on Test Set
# ============================================================
def evaluate_models(multi_models, multi_scaler, single_models, single_scaler,
                    X_te, y_te, selected_mask, imax_idx, feature_cols):
    """Evaluate both multi-feature and single-feature models on test set."""

    X_te_multi = X_te[:, selected_mask]
    X_te_multi_scaled = multi_scaler.transform(X_te_multi)

    multi_results = {}
    for name, entry in multi_models.items():
        y_pred = entry["model"].predict(X_te_multi_scaled).ravel()
        multi_results[name] = {
            "y_true": y_te,
            "y_pred": y_pred,
            "residuals": y_te - y_pred,
            "R2": r2_score(y_te, y_pred),
            "RMSE": np.sqrt(mean_squared_error(y_te, y_pred)),
            "MAE": mean_absolute_error(y_te, y_pred),
            "params": entry["params"],
        }

    X_te_single = X_te[:, imax_idx].reshape(-1, 1)
    X_te_single_scaled = single_scaler.transform(X_te_single)

    single_results = {}
    for name, entry in single_models.items():
        y_pred = entry["model"].predict(X_te_single_scaled).ravel()
        single_results[name] = {
            "y_true": y_te,
            "y_pred": y_pred,
            "residuals": y_te - y_pred,
            "R2": r2_score(y_te, y_pred),
            "RMSE": np.sqrt(mean_squared_error(y_te, y_pred)),
            "MAE": mean_absolute_error(y_te, y_pred),
            "params": entry["params"],
        }

    print(f"\n[Test Set Evaluation] {len(y_te)} samples")
    print("\n" + "=" * 60)
    print("Multi-Feature Models (RFECV selected)")
    print("=" * 60)
    print(f"{'Model':<8s} {'R2':>8s} {'RMSE':>8s} {'MAE':>8s}")
    print("-" * 32)
    multi_best = max(multi_results, key=lambda k: multi_results[k]["R2"])
    for name in ["LR", "SVR", "RF", "GPR"]:
        r = multi_results[name]
        tag = " <-- BEST" if name == multi_best else ""
        print(f"{name:<8s} {r['R2']:8.4f} {r['RMSE']:8.4f} {r['MAE']:8.4f}{tag}")

    print("\n" + "=" * 60)
    print("Single-Feature Models (Imax only)")
    print("=" * 60)
    print(f"{'Model':<8s} {'R2':>8s} {'RMSE':>8s} {'MAE':>8s}")
    print("-" * 32)
    single_best = max(single_results, key=lambda k: single_results[k]["R2"])
    for name in ["LR", "SVR", "RF", "GPR"]:
        r = single_results[name]
        tag = " <-- BEST" if name == single_best else ""
        print(f"{name:<8s} {r['R2']:8.4f} {r['RMSE']:8.4f} {r['MAE']:8.4f}{tag}")

    return multi_results, single_results, multi_best, single_best


# ============================================================
# 8. Friedman Test (on test set residuals)
# ============================================================
def run_friedman_test(multi_results, single_results):
    """Run Friedman test on both multi and single feature results."""
    names = ["LR", "SVR", "RF", "GPR"]

    multi_abs_errors = {n: np.abs(multi_results[n]["residuals"]) for n in names}
    n = len(multi_abs_errors["LR"])

    ranks = np.zeros((4, n))
    for i in range(n):
        order = np.argsort([multi_abs_errors[n][i] for n in names])
        for r, idx in enumerate(order):
            ranks[idx, i] = r + 1
    multi_mean_ranks = ranks.mean(axis=1)

    chi2_m, p_m = friedmanchisquare(*[multi_abs_errors[n] for n in names])

    single_abs_errors = {n: np.abs(single_results[n]["residuals"]) for n in names}
    ranks_s = np.zeros((4, n))
    for i in range(n):
        order = np.argsort([single_abs_errors[n][i] for n in names])
        for r, idx in enumerate(order):
            ranks_s[idx, i] = r + 1
    single_mean_ranks = ranks_s.mean(axis=1)

    chi2_s, p_s = friedmanchisquare(*[single_abs_errors[n] for n in names])

    print(f"\n[Friedman Test]")
    print(f"Multi-Feature: chi2={chi2_m:.2f}, p={p_m:.6f} {'***' if p_m < 0.05 else 'n.s.'}")
    for i, n in enumerate(names):
        print(f"  {n}: mean rank = {multi_mean_ranks[i]:.3f}")

    print(f"\nSingle-Feature: chi2={chi2_s:.2f}, p={p_s:.6f} {'***' if p_s < 0.05 else 'n.s.'}")
    for i, n in enumerate(names):
        print(f"  {n}: mean rank = {single_mean_ranks[i]:.3f}")

    return chi2_m, p_m, multi_mean_ranks, chi2_s, p_s, single_mean_ranks


# ============================================================
# 9. Real Sample Prediction (24 samples)
# ============================================================
def predict_real_samples(multi_models, multi_scaler, single_models, single_scaler,
                         selected_mask, imax_idx, feature_cols, best_multi, best_single):
    """Predict real samples with matrix type differentiation and pg/mL concentration display."""

    df_real = pd.read_excel(str(REAL_FILE), sheet_name="Sheet1")
    if ACTUAL_SPIKED_COL not in df_real.columns:
        raise ValueError(f"{REAL_FILE.name} Sheet1 requires {ACTUAL_SPIKED_COL} (pg/mL)")
    spiked_pgmL = pd.to_numeric(df_real[ACTUAL_SPIKED_COL], errors="coerce").to_numpy(dtype=float)
    if not (np.isfinite(spiked_pgmL) & (spiked_pgmL > 0)).all():
        raise ValueError(f"{ACTUAL_SPIKED_COL} must contain finite concentrations above zero")
    y_spiked = df_real["加标lgC"].values

    if "基质" in df_real.columns:
        matrix_col = "基质"
    elif "Matrix" in df_real.columns:
        matrix_col = "Matrix"
    else:
        df_real["基质"] = "Unknown"
        matrix_col = "基质"
        print(f"\n[Warning] No matrix column found. Created 'Unknown' for all samples.")

    X_real_multi = df_real[feature_cols].values[:, selected_mask]
    X_real_multi_scaled = multi_scaler.transform(X_real_multi)

    multi_preds = {}
    for name in ["LR", "SVR", "RF", "GPR"]:
        multi_preds[name] = multi_models[name]["model"].predict(X_real_multi_scaled).ravel()

    X_real_single = df_real[["Imax"]].values
    X_real_single_scaled = single_scaler.transform(X_real_single)

    single_preds = {}
    for name in ["LR", "SVR", "RF", "GPR"]:
        single_preds[name] = single_models[name]["model"].predict(X_real_single_scaled).ravel()

    df_out = df_real.copy()
    df_out["Spiked_Conc_pgmL"] = spiked_pgmL
    df_out["Spiked_Conc_ngmL"] = spiked_pgmL / 1000.0

    for name in ["LR", "SVR", "RF", "GPR"]:
        df_out[f"Multi_Pred_{name}_lgC"] = multi_preds[name]
        df_out[f"Multi_Pred_{name}_Conc_ngmL"] = np.power(10, multi_preds[name])
        pred_pgmL = df_out[f"Multi_Pred_{name}_Conc_ngmL"] * 1000.0
        df_out[f"Multi_Pred_{name}_Conc_pgmL"] = pred_pgmL
        df_out[f"Multi_Recovery_{name}_pct"] = pred_pgmL / spiked_pgmL * 100.0
        df_out[f"Multi_AbsErr_{name}_lgC"] = np.abs(multi_preds[name] - y_spiked)

        df_out[f"Single_Pred_{name}_lgC"] = single_preds[name]
        df_out[f"Single_Pred_{name}_Conc_ngmL"] = np.power(10, single_preds[name])
        pred_pgmL = df_out[f"Single_Pred_{name}_Conc_ngmL"] * 1000.0
        df_out[f"Single_Pred_{name}_Conc_pgmL"] = pred_pgmL
        df_out[f"Single_Recovery_{name}_pct"] = pred_pgmL / spiked_pgmL * 100.0
        df_out[f"Single_AbsErr_{name}_lgC"] = np.abs(single_preds[name] - y_spiked)

    # Traditional ECL method LOD (ng/mL)
    # Update this value if the experimentally established LOD changes.
    TRADITIONAL_LOD_NG_ML = 0.000453

    # Flag predictions relative to the traditional method LOD.
    # These flags do not establish a validated ML LOD or LOQ.
    for name in ["LR", "SVR", "RF", "GPR"]:
        multi_conc = df_out[f"Multi_Pred_{name}_Conc_ngmL"]
        single_conc = df_out[f"Single_Pred_{name}_Conc_ngmL"]

        df_out[f"Multi_{name}_LOD_Status"] = np.where(
            multi_conc >= TRADITIONAL_LOD_NG_ML,
            "At_or_above_traditional_LOD",
            "Below_traditional_LOD"
        )

        df_out[f"Single_{name}_LOD_Status"] = np.where(
            single_conc >= TRADITIONAL_LOD_NG_ML,
            "At_or_above_traditional_LOD",
            "Below_traditional_LOD"
        )

    print(
        f"[LOD note] Predictions below {TRADITIONAL_LOD_NG_ML} ng/mL "
        "are flagged as below the traditional method LOD. "
        "This flag does not demonstrate validated ML quantification "
        "below that concentration."
    )

    print(f"\n[Real Samples] 24 samples")
    print(f"Concentration unit: ng/mL (lgC) → pg/mL (×1000)")
    print(f"Matrix types detected: {df_out[matrix_col].unique().tolist()}")
    print(f"Multi-feature best model: {best_multi}")
    print(f"Single-feature best model: {best_single}")
    print(f"Multi-features used: {[f for f, m in zip(feature_cols, selected_mask) if m]}")

    print(f"\n{'=' * 90}")
    print(f"REAL SAMPLE PREDICTION SUMMARY (Concentrations in pg/mL)")
    print(f"{'=' * 90}")

    for matrix in sorted(df_out[matrix_col].unique()):
        df_matrix = df_out[df_out[matrix_col] == matrix]

        print(f"\n{'=' * 70}")
        print(f"Matrix: {matrix} (n={len(df_matrix)} samples)")
        print(f"{'=' * 70}")

        print(f"\n[Multi-Feature - {matrix}]")
        header = f"{'lgC':>6s} {'N':>3s} {'Spiked_pgmL':>14s}"
        for name in ["LR", "SVR", "RF", "GPR"]:
            header += f" {'Pred_' + name:>12s} {'Rec_' + name:>9s} {'RSD(R)_' + name:>11s} {'RSD(I)_' + name:>11s}"
        print(header)
        print("-" * (9 + 4 * 48))

        for spiked_pgmL, sub in df_matrix.groupby("Spiked_Conc_pgmL"):
            conc = np.log10(spiked_pgmL / 1000.0)
            line = f"{conc:>6.1f} {len(sub):>3d} {spiked_pgmL:>14.2f}"

            for name in ["LR", "SVR", "RF", "GPR"]:
                pred_pgmL = sub[f"Multi_Pred_{name}_Conc_pgmL"].mean()
                rec = sub[f"Multi_Recovery_{name}_pct"]
                rec_mean = rec.mean()
                rsd_r = calc_recovery_rsd(rec)
                rsd_i = calc_signal_rsd(sub["Imax"].values)
                line += f" {pred_pgmL:>12.2f} {rec_mean:>9.1f} {rsd_r:>11.2f} {rsd_i:>11.2f}"
            print(line)

        print(f"\n[Single-Feature (Imax) - {matrix}]")
        header = f"{'lgC':>6s} {'N':>3s} {'Spiked_pgmL':>14s}"
        for name in ["LR", "SVR", "RF", "GPR"]:
            header += f" {'Pred_' + name:>12s} {'Rec_' + name:>9s} {'RSD(R)_' + name:>11s} {'RSD(I)_' + name:>11s}"
        print(header)
        print("-" * (9 + 4 * 48))

        for spiked_pgmL, sub in df_matrix.groupby("Spiked_Conc_pgmL"):
            conc = np.log10(spiked_pgmL / 1000.0)
            line = f"{conc:>6.1f} {len(sub):>3d} {spiked_pgmL:>14.2f}"

            for name in ["LR", "SVR", "RF", "GPR"]:
                pred_pgmL = sub[f"Single_Pred_{name}_Conc_pgmL"].mean()
                rec = sub[f"Single_Recovery_{name}_pct"]
                rec_mean = rec.mean()
                rsd_r = calc_recovery_rsd(rec)
                rsd_i = calc_signal_rsd(sub["Imax"].values)
                line += f" {pred_pgmL:>12.2f} {rec_mean:>9.1f} {rsd_r:>11.2f} {rsd_i:>11.2f}"
            print(line)

    print(f"\n{'=' * 90}")
    print(f"OVERALL SUMMARY (All Matrices Combined) - Concentrations in pg/mL")
    print(f"{'=' * 90}")

    print(f"\n[Multi-Feature - Overall]")
    header = f"{'lgC':>6s} {'N':>3s} {'Spiked_pgmL':>14s}"
    for name in ["LR", "SVR", "RF", "GPR"]:
        header += f" {'Pred_' + name:>12s} {'Rec_' + name:>9s} {'RSD(R)_' + name:>11s} {'RSD(I)_' + name:>11s}"
    print(header)
    print("-" * (9 + 4 * 48))

    for spiked_pgmL, sub in df_out.groupby("Spiked_Conc_pgmL"):
        conc = np.log10(spiked_pgmL / 1000.0)
        line = f"{conc:>6.1f} {len(sub):>3d} {spiked_pgmL:>14.2f}"

        for name in ["LR", "SVR", "RF", "GPR"]:
            pred_pgmL = sub[f"Multi_Pred_{name}_Conc_pgmL"].mean()
            rec = sub[f"Multi_Recovery_{name}_pct"]
            rec_mean = rec.mean()
            rsd_r = calc_recovery_rsd(rec)
            rsd_i = calc_signal_rsd(sub["Imax"].values)
            line += f" {pred_pgmL:>12.2f} {rec_mean:>9.1f} {rsd_r:>11.2f} {rsd_i:>11.2f}"
        print(line)

    print(f"\n[Single-Feature (Imax) - Overall]")
    header = f"{'lgC':>6s} {'N':>3s} {'Spiked_pgmL':>14s}"
    for name in ["LR", "SVR", "RF", "GPR"]:
        header += f" {'Pred_' + name:>12s} {'Rec_' + name:>9s} {'RSD(R)_' + name:>11s} {'RSD(I)_' + name:>11s}"
    print(header)
    print("-" * (9 + 4 * 48))

    for spiked_pgmL, sub in df_out.groupby("Spiked_Conc_pgmL"):
        conc = np.log10(spiked_pgmL / 1000.0)
        line = f"{conc:>6.1f} {len(sub):>3d} {spiked_pgmL:>14.2f}"

        for name in ["LR", "SVR", "RF", "GPR"]:
            pred_pgmL = sub[f"Single_Pred_{name}_Conc_pgmL"].mean()
            rec = sub[f"Single_Recovery_{name}_pct"]
            rec_mean = rec.mean()
            rsd_r = calc_recovery_rsd(rec)
            rsd_i = calc_signal_rsd(sub["Imax"].values)
            line += f" {pred_pgmL:>12.2f} {rec_mean:>9.1f} {rsd_r:>11.2f} {rsd_i:>11.2f}"
        print(line)

    cols_order = ["Sample_ID", "加标lgC", "Spiked_Conc_ngmL", "Spiked_Conc_pgmL", matrix_col, "Imax"]
    for name in ["LR", "SVR", "RF", "GPR"]:

        cols_order.extend([
            f"Multi_Pred_{name}_lgC",
            f"Multi_Pred_{name}_Conc_ngmL",
            f"Multi_Pred_{name}_Conc_pgmL",
            f"Multi_Recovery_{name}_pct",
            f"Multi_AbsErr_{name}_lgC",
            f"Multi_{name}_LOD_Status",

            f"Single_Pred_{name}_lgC",
            f"Single_Pred_{name}_Conc_ngmL",
            f"Single_Pred_{name}_Conc_pgmL",
            f"Single_Recovery_{name}_pct",
            f"Single_AbsErr_{name}_lgC",
            f"Single_{name}_LOD_Status"
        ])

    cols_order = [c for c in cols_order if c in df_out.columns]
    df_out_sorted = df_out[cols_order]

    csv_path = RESULT_DIR / "real_prediction_comparison.csv"

    max_retries = 3
    for attempt in range(max_retries):
        try:
            df_out_sorted.to_csv(csv_path, index=False, encoding="utf-8-sig")
            print(f"\n[Save] Successfully saved to {csv_path}")
            break
        except PermissionError as e:
            print(f"\n[Warning] Attempt {attempt + 1}/{max_retries}: File is locked")
            if attempt < max_retries - 1:
                print(f"  Please close any program that might be using the file (e.g., Excel)")
                print(f"  Retrying in 3 seconds...")
                time.sleep(3)
            else:
                print(f"\n[Error] Could not save file after {max_retries} attempts")
                fallback_path = RESULT_DIR / f"real_prediction_comparison_backup_{int(time.time())}.csv"
                df_out_sorted.to_csv(fallback_path, index=False, encoding="utf-8-sig")
                print(f"  Saved as fallback: {fallback_path}")

    summary_by_matrix = []
    for matrix in sorted(df_out[matrix_col].unique()):
        df_matrix = df_out[df_out[matrix_col] == matrix]
        for spiked_pgmL, sub in df_matrix.groupby("Spiked_Conc_pgmL"):
            row = {
                "Matrix": matrix,
                "lgC": np.log10(spiked_pgmL / 1000.0),
                "Spiked_Conc_ngmL": spiked_pgmL / 1000.0,
                "Spiked_Conc_pgmL": spiked_pgmL,
                "N": len(sub)
            }
            for name in ["LR", "SVR", "RF", "GPR"]:
                rec_multi = sub[f"Multi_Recovery_{name}_pct"]
                row[f"Multi_{name}_Recovery_%"] = round(rec_multi.mean(), 1)
                row[f"Multi_{name}_Recovery_RSD_%"] = round(calc_recovery_rsd(rec_multi), 2)

                rec_single = sub[f"Single_Recovery_{name}_pct"]
                row[f"Single_{name}_Recovery_%"] = round(rec_single.mean(), 1)
                row[f"Single_{name}_Recovery_RSD_%"] = round(calc_recovery_rsd(rec_single), 2)

                imax_vals = sub["Imax"].values
                row[f"Imax_Signal_RSD_%"] = round(calc_signal_rsd(imax_vals), 2)

            summary_by_matrix.append(row)

    summary_df = pd.DataFrame(summary_by_matrix)
    summary_df.to_csv(RESULT_DIR / "real_sample_summary_by_matrix.csv", index=False, encoding="utf-8-sig")
    print(f"[Save] Summary by matrix saved to real_sample_summary_by_matrix.csv")

    conc_table = []
    for spiked_pgmL, sub_all in df_out.groupby("Spiked_Conc_pgmL"):
        row = {
            "lgC": np.log10(spiked_pgmL / 1000.0),
            "Spiked_Conc_pgmL": spiked_pgmL,
            "N": len(sub_all),
        }

        for name in ["LR", "SVR", "RF", "GPR"]:
            row[f"Multi_{name}_Pred_pgmL"] = round(sub_all[f"Multi_Pred_{name}_Conc_pgmL"].mean(), 2)
            row[f"Multi_{name}_Recovery_%"] = round(sub_all[f"Multi_Recovery_{name}_pct"].mean(), 1)
            row[f"Multi_{name}_Recovery_RSD_%"] = round(
                calc_recovery_rsd(sub_all[f"Multi_Recovery_{name}_pct"]), 2)

        for name in ["LR", "SVR", "RF", "GPR"]:
            row[f"Single_{name}_Pred_pgmL"] = round(sub_all[f"Single_Pred_{name}_Conc_pgmL"].mean(), 2)
            row[f"Single_{name}_Recovery_%"] = round(sub_all[f"Single_Recovery_{name}_pct"].mean(), 1)
            row[f"Single_{name}_Recovery_RSD_%"] = round(
                calc_recovery_rsd(sub_all[f"Single_Recovery_{name}_pct"]), 2)

        for matrix in sorted(df_out[matrix_col].unique()):
            sub_matrix = sub_all[sub_all[matrix_col] == matrix]
            if len(sub_matrix) > 0:
                imax_vals = sub_matrix["Imax"].values
                row[f"Imax_Signal_RSD_{matrix}_%"] = round(calc_signal_rsd(imax_vals), 2)

        conc_table.append(row)

    conc_df = pd.DataFrame(conc_table)
    conc_df.to_csv(RESULT_DIR / "concentration_summary_pgmL.csv", index=False, encoding="utf-8-sig")
    print(f"[Save] Concentration summary (pg/mL) saved to concentration_summary_pgmL.csv")

    return df_out


# ============================================================
# 10. Comparison Plots
# ============================================================
def plot_comparison(multi_results, single_results, df_real):
    """Create comparison plots for single vs multi feature models."""
    models = ["LR", "SVR", "RF", "GPR"]
    metrics = ["R2", "RMSE", "MAE"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    for idx, (ax, metric) in enumerate(zip(axes, metrics)):
        multi_vals = [multi_results[m][metric] for m in models]
        single_vals = [single_results[m][metric] for m in models]

        x = np.arange(len(models))
        width = 0.35

        bars1 = ax.bar(x - width / 2, multi_vals, width, label='Multi-Feature (RFECV)',
                       color='#2E86C1', alpha=0.8)
        bars2 = ax.bar(x + width / 2, single_vals, width, label='Single-Feature (Imax)',
                       color='#E74C3C', alpha=0.8)

        for bar in bars1:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2., height + 0.02,
                    f'{height:.3f}', ha='center', va='bottom', fontsize=8)
        for bar in bars2:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2., height + 0.02,
                    f'{height:.3f}', ha='center', va='bottom', fontsize=8)

        ax.set_xlabel('Models')
        ax.set_ylabel(metric)
        ax.set_title(f'{metric} Comparison')
        ax.set_xticks(x)
        ax.set_xticklabels(models)
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')

    plt.suptitle('Single Feature (Imax) vs Multi Feature (RFECV) Performance on Test Set',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    fig.savefig(RESULT_DIR / "performance_comparison.png")
    plt.close(fig)
    print("[Fig] performance_comparison.png")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    ax1 = axes[0]
    for name in models:
        rec = df_real[f"Multi_Recovery_{name}_pct"]
        ax1.plot(range(len(rec)), rec, 'o-', label=name, alpha=0.7, markersize=6)
    ax1.axhline(100, color='red', linestyle='--', alpha=0.5, label='100% ideal')
    ax1.set_xlabel('Sample Index')
    ax1.set_ylabel('Recovery (%)')
    ax1.set_title('Multi-Feature (RFECV) - Recovery')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0, 150)

    ax2 = axes[1]
    for name in models:
        rec = df_real[f"Single_Recovery_{name}_pct"]
        ax2.plot(range(len(rec)), rec, 'o-', label=name, alpha=0.7, markersize=6)
    ax2.axhline(100, color='red', linestyle='--', alpha=0.5, label='100% ideal')
    ax2.set_xlabel('Sample Index')
    ax2.set_ylabel('Recovery (%)')
    ax2.set_title('Single-Feature (Imax) - Recovery')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(0, 150)

    plt.suptitle('Recovery Comparison: Single vs Multi Feature on Real Samples',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    fig.savefig(RESULT_DIR / "recovery_comparison.png")
    plt.close(fig)
    print("[Fig] recovery_comparison.png")

    best_multi = max(multi_results, key=lambda k: multi_results[k]["R2"])
    best_single = max(single_results, key=lambda k: single_results[k]["R2"])

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    ax1 = axes[0]
    r = multi_results[best_multi]
    ax1.scatter(r["y_true"], r["y_pred"], c='#2E86C1', alpha=0.7,
                edgecolors='k', linewidth=0.5, s=50, label='Multi-Feature')
    lims = [min(r["y_true"]) - 0.5, max(r["y_true"]) + 0.5]
    ax1.plot(lims, lims, "k--", linewidth=1, alpha=0.6, label="y=x")
    ax1.set_xlim(lims)
    ax1.set_ylim(lims)
    ax1.set_xlabel("True lgC")
    ax1.set_ylabel("Predicted lgC")
    ax1.set_title(f"{best_multi} (Multi-Feature)\nR2={r['R2']:.4f}, RMSE={r['RMSE']:.4f}")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_aspect("equal")

    ax2 = axes[1]
    r = single_results[best_single]
    ax2.scatter(r["y_true"], r["y_pred"], c='#E74C3C', alpha=0.7,
                edgecolors='k', linewidth=0.5, s=50, label='Single-Feature')
    lims = [min(r["y_true"]) - 0.5, max(r["y_true"]) + 0.5]
    ax2.plot(lims, lims, "k--", linewidth=1, alpha=0.6, label="y=x")
    ax2.set_xlim(lims)
    ax2.set_ylim(lims)
    ax2.set_xlabel("True lgC")
    ax2.set_ylabel("Predicted lgC")
    ax2.set_title(f"{best_single} (Single-Feature)\nR2={r['R2']:.4f}, RMSE={r['RMSE']:.4f}")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_aspect("equal")

    plt.suptitle('Best Model Comparison: Multi vs Single Feature',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    fig.savefig(RESULT_DIR / "best_model_comparison.png")
    plt.close(fig)
    print("[Fig] best_model_comparison.png")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    concs = sorted(np.unique(multi_results["LR"]["y_true"]))

    ax1 = axes[0]
    x = np.arange(len(concs))
    width = 0.2
    colors = {"LR": "#E74C3C", "SVR": "#3498DB", "RF": "#2ECC71", "GPR": "#9B59B6"}
    for i, name in enumerate(["LR", "SVR", "RF", "GPR"]):
        means, stds = [], []
        for c in concs:
            mask = np.abs(multi_results[name]["y_true"] - c) < 0.01
            ae = np.abs(multi_results[name]["residuals"][mask])
            means.append(ae.mean())
            stds.append(ae.std())
        offset = (i - 1.5) * width
        ax1.bar(x + offset, means, width, yerr=stds, label=name,
                color=colors[name], alpha=0.85, edgecolor="k", linewidth=0.5, capsize=2)
    ax1.set_xlabel("lgC")
    ax1.set_ylabel("Mean Absolute Error")
    ax1.set_title("Multi-Feature (RFECV)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([str(c) for c in concs])
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3, axis="y")

    ax2 = axes[1]
    for i, name in enumerate(["LR", "SVR", "RF", "GPR"]):
        means, stds = [], []
        for c in concs:
            mask = np.abs(single_results[name]["y_true"] - c) < 0.01
            ae = np.abs(single_results[name]["residuals"][mask])
            means.append(ae.mean())
            stds.append(ae.std())
        offset = (i - 1.5) * width
        ax2.bar(x + offset, means, width, yerr=stds, label=name,
                color=colors[name], alpha=0.85, edgecolor="k", linewidth=0.5, capsize=2)
    ax2.set_xlabel("lgC")
    ax2.set_ylabel("Mean Absolute Error")
    ax2.set_title("Single-Feature (Imax)")
    ax2.set_xticks(x)
    ax2.set_xticklabels([str(c) for c in concs])
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3, axis="y")

    plt.suptitle('Residual Comparison: Multi vs Single Feature',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    fig.savefig(RESULT_DIR / "residual_comparison.png")
    plt.close(fig)
    print("[Fig] residual_comparison.png")


# ============================================================
# 11. Summary Table
# ============================================================
def create_summary_table(multi_results, single_results):
    """Create summary table comparing multi vs single feature performance."""
    models = ["LR", "SVR", "RF", "GPR"]
    summary_data = []

    for name in models:
        m = multi_results[name]
        s = single_results[name]
        summary_data.append({
            "Model": name,
            "Multi_R2": round(m["R2"], 4),
            "Single_R2": round(s["R2"], 4),
            "R2_Improvement": round((m["R2"] - s["R2"]) * 100, 2),
            "Multi_RMSE": round(m["RMSE"], 4),
            "Single_RMSE": round(s["RMSE"], 4),
            "RMSE_Improvement": round((s["RMSE"] - m["RMSE"]) / s["RMSE"] * 100, 2),
            "Multi_MAE": round(m["MAE"], 4),
            "Single_MAE": round(s["MAE"], 4),
            "MAE_Improvement": round((s["MAE"] - m["MAE"]) / s["MAE"] * 100, 2),
        })

    summary_df = pd.DataFrame(summary_data)
    summary_df.to_csv(RESULT_DIR / "comparison_summary.csv", index=False)

    print("\n" + "=" * 80)
    print("Single vs Multi Feature Performance Comparison Summary")
    print("=" * 80)
    print(f"{'Model':<8s} {'Multi_R2':>10s} {'Single_R2':>10s} {'R2_Imp%':>8s} "
          f"{'Multi_RMSE':>12s} {'Single_RMSE':>12s} {'RMSE_Imp%':>10s}")
    print("-" * 80)
    for row in summary_data:
        print(f"{row['Model']:<8s} {row['Multi_R2']:>10.4f} {row['Single_R2']:>10.4f} "
              f"{row['R2_Improvement']:>8.2f} {row['Multi_RMSE']:>12.4f} "
              f"{row['Single_RMSE']:>12.4f} {row['RMSE_Improvement']:>10.2f}")
    print("=" * 80)

    return summary_df


# ============================================================
# 12. Export Detailed Results to CSV
# ============================================================
def export_detailed_results(multi_results, single_results, multi_mean_ranks, single_mean_ranks,
                            chi2_m, p_m, chi2_s, p_s, feature_cols, selected_features,
                            df_real, rfecv, best_multi, best_single):
    """Export all detailed results to CSV files including recovery comparison."""

    models = ["LR", "SVR", "RF", "GPR"]

    print(f"\n[Export] Saving detailed results...")

    # 1. Model performance comparison
    performance_data = []
    for name in models:
        m = multi_results[name]
        s = single_results[name]
        performance_data.append({
            "Model": name,
            "Multi_R2": round(m["R2"], 4),
            "Multi_RMSE": round(m["RMSE"], 4),
            "Multi_MAE": round(m["MAE"], 4),
            "Single_R2": round(s["R2"], 4),
            "Single_RMSE": round(s["RMSE"], 4),
            "Single_MAE": round(s["MAE"], 4),
            "R2_Improvement_%": round((m["R2"] - s["R2"]) * 100, 2),
            "RMSE_Improvement_%": round((s["RMSE"] - m["RMSE"]) / s["RMSE"] * 100, 2),
            "MAE_Improvement_%": round((s["MAE"] - m["MAE"]) / s["MAE"] * 100, 2),
        })

    performance_df = pd.DataFrame(performance_data)
    performance_df.to_csv(RESULT_DIR / "model_performance_comparison.csv", index=False)
    print(f"  -> model_performance_comparison.csv")

    # 2. Friedman test results
    friedman_data = []
    for i, name in enumerate(models):
        friedman_data.append({
            "Model": name,
            "Multi_Mean_Rank": round(multi_mean_ranks[i], 3),
            "Single_Mean_Rank": round(single_mean_ranks[i], 3),
        })

    friedman_data.append({
        "Model": "Friedman_Test",
        "Multi_Mean_Rank": round(chi2_m, 3),
        "Single_Mean_Rank": round(chi2_s, 3),
    })
    friedman_data.append({
        "Model": "Friedman_p_value",
        "Multi_Mean_Rank": p_m,
        "Single_Mean_Rank": p_s,
    })

    friedman_df = pd.DataFrame(friedman_data)
    friedman_df.to_csv(RESULT_DIR / "friedman_test_results.csv", index=False)
    print(f"  -> friedman_test_results.csv")

    # 3. Feature selection results
    feature_data = []
    for i, feat in enumerate(feature_cols):
        feature_data.append({
            "Feature": feat,
            "RFECV_Ranking": int(rfecv.ranking_[i]),
            "Selected": "Yes" if rfecv.support_[i] else "No",
        })

    feature_df = pd.DataFrame(feature_data)
    feature_df = feature_df.sort_values("RFECV_Ranking")
    feature_df.to_csv(RESULT_DIR / "feature_selection_results.csv", index=False)
    print(f"  -> feature_selection_results.csv")

    # 4. Real sample recovery comparison
    recovery_comparison = []
    for spiked_pgmL, sub in df_real.groupby("Spiked_Conc_pgmL"):
        row = {
            "lgC": np.log10(spiked_pgmL / 1000.0),
            "Spiked_Conc_pgmL": spiked_pgmL,
            "N": len(sub),
        }

        for name in ["LR", "SVR", "RF", "GPR"]:
            rec_multi = sub[f"Multi_Recovery_{name}_pct"]
            row[f"Multi_{name}_Recovery_Mean_%"] = round(rec_multi.mean(), 1)
            row[f"Multi_{name}_Recovery_RSD_%"] = round(calc_recovery_rsd(rec_multi), 2)

            rec_single = sub[f"Single_Recovery_{name}_pct"]
            row[f"Single_{name}_Recovery_Mean_%"] = round(rec_single.mean(), 1)
            row[f"Single_{name}_Recovery_RSD_%"] = round(calc_recovery_rsd(rec_single), 2)

            row[f"Diff_{name}_Recovery_%"] = round(rec_multi.mean() - rec_single.mean(), 1)

        recovery_comparison.append(row)

    recovery_comparison_df = pd.DataFrame(recovery_comparison)
    recovery_comparison_df.to_csv(RESULT_DIR / "real_sample_recovery_comparison.csv", index=False)
    print(f"  -> real_sample_recovery_comparison.csv")

    # 5. RFECV CV results
    rfecv_cv_data = []
    for i, (n_feat, mean_score, std_score) in enumerate(zip(
            rfecv.cv_results_["n_features"],
            rfecv.cv_results_["mean_test_score"],
            rfecv.cv_results_["std_test_score"]
    )):
        rfecv_cv_data.append({
            "Number_of_Features": int(n_feat),
            "CV_Mean_RMSE": round(-mean_score, 4),
            "CV_Std_RMSE": round(std_score, 4),
        })

    rfecv_cv_df = pd.DataFrame(rfecv_cv_data)
    rfecv_cv_df = rfecv_cv_df.sort_values("Number_of_Features")
    rfecv_cv_df.to_csv(RESULT_DIR / "rfecv_cv_results.csv", index=False)
    print(f"  -> rfecv_cv_results.csv")

    # 6. Overall statistics
    overall_stats = {
        "Metric": [
            "Multi_Best_Model",
            "Single_Best_Model",
            "Multi_Best_R2",
            "Single_Best_R2",
            "Multi_Best_RMSE",
            "Single_Best_RMSE",
            "Multi_Best_MAE",
            "Single_Best_MAE",
            "Selected_Features_Count",
            "Selected_Features",
        ],
        "Value": [
            best_multi,
            best_single,
            round(multi_results[best_multi]["R2"], 4),
            round(single_results[best_single]["R2"], 4),
            round(multi_results[best_multi]["RMSE"], 4),
            round(single_results[best_single]["RMSE"], 4),
            round(multi_results[best_multi]["MAE"], 4),
            round(single_results[best_single]["MAE"], 4),
            len(selected_features),
            ", ".join(selected_features),
        ]
    }

    overall_stats_df = pd.DataFrame(overall_stats)
    overall_stats_df.to_csv(RESULT_DIR / "overall_statistics.csv", index=False)
    print(f"  -> overall_statistics.csv")

    print(f"\n[Export Summary] All CSV files saved to {RESULT_DIR}/")

    return performance_df, friedman_df, feature_df, recovery_comparison_df


# ============================================================
# 13. Save Predictions for Excel and Create Additional Plots
# ============================================================
def save_predictions_and_plots(X_tr, y_tr, X_te, y_te, single_models, single_scaler,
                                imax_idx, feature_cols, RESULT_DIR):
    """
    保存训练集和测试集的单特征值模型预测结果到Excel，
    并生成散点组合图和小提琴图
    """

    models = ["LR", "SVR", "RF", "GPR"]

    # 处理训练集
    X_tr_single = X_tr[:, imax_idx].reshape(-1, 1)
    X_tr_scaled = single_scaler.transform(X_tr_single)

    # 处理测试集
    X_te_single = X_te[:, imax_idx].reshape(-1, 1)
    X_te_scaled = single_scaler.transform(X_te_single)

    # 存储预测结果
    train_predictions = {}
    test_predictions = {}

    for name in models:
        model = single_models[name]["model"]
        train_pred = model.predict(X_tr_scaled).ravel()
        test_pred = model.predict(X_te_scaled).ravel()
        train_predictions[name] = train_pred
        test_predictions[name] = test_pred

    # ============================================================
    # 创建Excel表格1: 训练集预测结果
    # ============================================================
    train_df = pd.DataFrame({
        "True_lgC": y_tr,
        "True_Conc_pgmL": np.power(10, y_tr) * 1000,
    })

    for name in models:
        train_df[f"Pred_{name}_lgC"] = train_predictions[name]
        train_df[f"Pred_{name}_Conc_pgmL"] = np.power(10, train_predictions[name]) * 1000
        train_df[f"Recovery_{name}_pct"] = (np.power(10, train_predictions[name]) / np.power(10, y_tr)) * 100

    # ============================================================
    # 创建Excel表格2: 测试集预测结果
    # ============================================================
    test_df = pd.DataFrame({
        "True_lgC": y_te,
        "True_Conc_pgmL": np.power(10, y_te) * 1000,
    })

    for name in models:
        test_df[f"Pred_{name}_lgC"] = test_predictions[name]
        test_df[f"Pred_{name}_Conc_pgmL"] = np.power(10, test_predictions[name]) * 1000
        test_df[f"Recovery_{name}_pct"] = (np.power(10, test_predictions[name]) / np.power(10, y_te)) * 100

    # 保存Excel文件
    with pd.ExcelWriter(RESULT_DIR / "single_feature_predictions.xlsx") as writer:
        train_df.to_excel(writer, sheet_name="Training_Set", index=False)
        test_df.to_excel(writer, sheet_name="Test_Set", index=False)

    print(f"[Excel] Saved to {RESULT_DIR / 'single_feature_predictions.xlsx'}")

    # ============================================================
    # 创建散点组合图 (预测值 vs 理论加标值)
    # ============================================================
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))

    # 获取所有浓度范围用于设置坐标轴
    all_true = np.concatenate([y_tr, y_te])
    all_conc = np.power(10, all_true) * 1000
    min_conc = all_conc.min() * 0.5
    max_conc = all_conc.max() * 1.5

    for ax, name in zip(axes.flatten(), models):
        # 训练集 - 蓝色点
        train_true_conc = np.power(10, y_tr) * 1000
        train_pred_conc = np.power(10, train_predictions[name]) * 1000
        ax.scatter(train_true_conc, train_pred_conc,
                   c='#2E86C1', alpha=0.6, s=40,
                   edgecolors='k', linewidth=0.5,
                   label=f'Training (n={len(y_tr)})')

        # 测试集 - 红色点
        test_true_conc = np.power(10, y_te) * 1000
        test_pred_conc = np.power(10, test_predictions[name]) * 1000
        ax.scatter(test_true_conc, test_pred_conc,
                   c='#E74C3C', alpha=0.6, s=40,
                   edgecolors='k', linewidth=0.5,
                   label=f'Test (n={len(y_te)})')

        # y = x 参考线
        lims = [min_conc, max_conc]
        ax.plot(lims, lims, 'k--', linewidth=1.5, alpha=0.7, label='y=x')

        # 计算R2 (分别计算训练集和测试集)
        r2_train = r2_score(y_tr, train_predictions[name])
        r2_test = r2_score(y_te, test_predictions[name])

        ax.set_xlabel('Spiked Concentration (pg/mL)', fontsize=11)
        ax.set_ylabel('Predicted Concentration (pg/mL)', fontsize=11)
        ax.set_title(f'{name}\nTrain R²={r2_train:.4f} | Test R²={r2_test:.4f}',
                     fontsize=12, fontweight='bold')
        ax.legend(loc='upper left', fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlim([min_conc, max_conc])
        ax.set_ylim([min_conc, max_conc])
        ax.set_aspect('equal')

    plt.suptitle('Single-Feature (Imax) Models: Predicted vs Spiked Concentration',
                 fontsize=16, fontweight='bold')
    plt.tight_layout()
    fig.savefig(RESULT_DIR / "single_feature_scatter_plots.png", dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"[Plot] Saved to {RESULT_DIR / 'single_feature_scatter_plots.png'}")

    # ============================================================
    # 创建回收率小提琴图 (Violin Plot)
    # ============================================================
    recovery_data = []
    dataset_labels = []
    model_labels = []

    for name in models:
        train_rec = (np.power(10, train_predictions[name]) / np.power(10, y_tr)) * 100
        for rec in train_rec:
            recovery_data.append(rec)
            dataset_labels.append('Training')
            model_labels.append(name)

        test_rec = (np.power(10, test_predictions[name]) / np.power(10, y_te)) * 100
        for rec in test_rec:
            recovery_data.append(rec)
            dataset_labels.append('Test')
            model_labels.append(name)

    rec_df = pd.DataFrame({
        'Recovery_%': recovery_data,
        'Dataset': dataset_labels,
        'Model': model_labels
    })

    fig, ax = plt.subplots(figsize=(12, 7))

    sns.violinplot(x='Model', y='Recovery_%', hue='Dataset', data=rec_df,
                   palette={'Training': '#2E86C1', 'Test': '#E74C3C'},
                   split=False, alpha=0.7, inner='quartile', ax=ax)

    ax.axhline(100, color='red', linestyle='--', linewidth=2, alpha=0.7, label='100% ideal')

    for i, name in enumerate(models):
        train_mean = rec_df[(rec_df['Model'] == name) & (rec_df['Dataset'] == 'Training')]['Recovery_%'].mean()
        test_mean = rec_df[(rec_df['Model'] == name) & (rec_df['Dataset'] == 'Test')]['Recovery_%'].mean()
        ax.scatter(i - 0.2, train_mean, color='#2E86C1', s=80, marker='D',
                   edgecolors='white', linewidth=1, zorder=5, label='Train Mean' if i == 0 else "")
        ax.scatter(i + 0.2, test_mean, color='#E74C3C', s=80, marker='D',
                   edgecolors='white', linewidth=1, zorder=5, label='Test Mean' if i == 0 else "")

    ax.set_xlabel('Model', fontsize=12)
    ax.set_ylabel('Recovery (%)', fontsize=12)
    ax.set_title('Recovery Distribution: Single-Feature (Imax) Models\nTraining vs Test Sets',
                 fontsize=14, fontweight='bold')
    ax.legend(loc='upper left', fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    fig.savefig(RESULT_DIR / "single_feature_recovery_violin.png", dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"[Plot] Saved to {RESULT_DIR / 'single_feature_recovery_violin.png'}")

    # ============================================================
    # 保存回收率统计汇总到CSV
    # ============================================================
    rec_summary = []
    for name in models:
        train_rec = (np.power(10, train_predictions[name]) / np.power(10, y_tr)) * 100
        test_rec = (np.power(10, test_predictions[name]) / np.power(10, y_te)) * 100

        rec_summary.append({
            "Model": name,
            "Train_Recovery_Mean_%": round(train_rec.mean(), 2),
            "Train_Recovery_Std_%": round(train_rec.std(ddof=1), 2),
            "Train_Recovery_RSD_%": round(calc_recovery_rsd(train_rec), 2),
            "Test_Recovery_Mean_%": round(test_rec.mean(), 2),
            "Test_Recovery_Std_%": round(test_rec.std(ddof=1), 2),
            "Test_Recovery_RSD_%": round(calc_recovery_rsd(test_rec), 2),
        })

    rec_summary_df = pd.DataFrame(rec_summary)
    rec_summary_df.to_csv(RESULT_DIR / "recovery_statistics.csv", index=False)
    print(f"[CSV] Saved to {RESULT_DIR / 'recovery_statistics.csv'}")

    return train_df, test_df, rec_df


# ============================================================
# Main
# ============================================================
def main():
    print("=" * 60)
    print("ECL-ML: Single vs Multi Feature Comparison with RFECV")
    print("=" * 60)
    print(f"Training set: 280 samples (70%)")
    print(f"Test set: 120 samples (30%)")
    print(f"Real samples: 24 samples")
    print("=" * 60)

    # Step 1: Load & Split
    X_tr, y_tr, X_te, y_te, feature_cols, df = load_and_split()

    # Step 2: RFECV on training set (280 samples)
    rfecv, selected_features, selected_mask = run_rfecv_on_training(X_tr, y_tr, feature_cols)

    # Step 3: RFECV Curve
    plot_rfecv_curve(rfecv, len(feature_cols))

    # Step 4: Feature importance summary
    plot_feature_importance_rfecv(rfecv, feature_cols, selected_mask)

    # Step 5: Correlation heatmap on training set
    corr_df = plot_correlation_heatmap(X_tr, feature_cols, y_tr)

    # Step 6: Train models on test set (120 samples)
    multi_models, multi_scaler, single_models, single_scaler, imax_idx = train_models_on_test(
        X_tr, y_tr, X_te, y_te, selected_mask, feature_cols
    )

    # Step 7: Evaluate on test set
    multi_results, single_results, best_multi, best_single = evaluate_models(
        multi_models, multi_scaler, single_models, single_scaler,
        X_te, y_te, selected_mask, imax_idx, feature_cols
    )

    # Step 8: Friedman test
    chi2_m, p_m, multi_mean_ranks, chi2_s, p_s, single_mean_ranks = run_friedman_test(
        multi_results, single_results
    )

    # Step 9: Real sample prediction (24 samples)
    df_real = predict_real_samples(
        multi_models, multi_scaler, single_models, single_scaler,
        selected_mask, imax_idx, feature_cols, best_multi, best_single
    )

    # Step 10: Comparison plots
    print(f"\n[Plots]")
    plot_comparison(multi_results, single_results, df_real)

    # Step 11: Summary table
    summary_df = create_summary_table(multi_results, single_results)

    # Step 12: Export detailed CSV results
    performance_df, friedman_df, feature_df, recovery_comparison_df = export_detailed_results(
        multi_results, single_results, multi_mean_ranks, single_mean_ranks,
        chi2_m, p_m, chi2_s, p_s, feature_cols, selected_features,
        df_real, rfecv, best_multi, best_single
    )

    # Step 13: Save single-feature predictions and create additional plots
    train_pred_df, test_pred_df, rec_df = save_predictions_and_plots(
        X_tr, y_tr, X_te, y_te, single_models, single_scaler,
        imax_idx, feature_cols, RESULT_DIR
    )

    # Save all models
    joblib.dump({
        "multi_models": multi_models,
        "multi_scaler": multi_scaler,
        "single_models": single_models,
        "single_scaler": single_scaler,
        "multi_results": multi_results,
        "single_results": single_results,
        "best_multi": best_multi,
        "best_single": best_single,
        "rfecv": rfecv,
        "selected_features": selected_features,
        "selected_mask": selected_mask,
        "multi_mean_ranks": multi_mean_ranks,
        "single_mean_ranks": single_mean_ranks,
        "friedman_multi": {"chi2": chi2_m, "p": p_m},
        "friedman_single": {"chi2": chi2_s, "p": p_s}
    }, MODEL_DIR / "comparison_models.joblib")

    # Save selected features info
    with open(RESULT_DIR / "selected_features.txt", "w") as f:
        f.write(f"Total features: {len(feature_cols)}\n")
        f.write(f"Selected features ({len(selected_features)}): {selected_features}\n")
        f.write(f"Feature rankings: {dict(zip(feature_cols, rfecv.ranking_))}\n")
        f.write(f"\nBest multi-feature model: {best_multi} (R2={multi_results[best_multi]['R2']:.4f})\n")
        f.write(f"Best single-feature model: {best_single} (R2={single_results[best_single]['R2']:.4f})\n")

    print(f"\n{'=' * 60}")
    print(f"Done!")
    print(f"Best multi-feature model: {best_multi} (R2={multi_results[best_multi]['R2']:.4f})")
    print(f"Best single-feature model: {best_single} (R2={single_results[best_single]['R2']:.4f})")
    print(f"Selected features: {selected_features}")
    print(f"Output: {OUTPUT_DIR}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()