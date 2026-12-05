"""
ECL-ML-Multifeature --- Nested LOGO-CV Training & Evaluation (Final)
=====================================================================
8 original ECL features, 6 models, nested LOGO-CV with full statistical
framework: paired T-test, Friedman + Nemenyi, Bootstrap 95% CIs,
Bootstrap prediction intervals for SVR (M3).

Models: M1(PLSR-Imax) M2(PLSR-multi) M3(SVR) M4(XGBoost)
        M5(GPR-Matern) M6(RandomForest) M7(MLR-multi)
"""

import json
import logging
import sys
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Dict, Optional

import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from scipy.stats import friedmanchisquare

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import (
    LeaveOneGroupOut,
    GroupKFold,
    GridSearchCV,
    RandomizedSearchCV,
)
from sklearn.feature_selection import RFECV
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, Matern
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.pipeline import Pipeline

import xgboost as xgb

warnings.filterwarnings("ignore")

# ============================================================
# Config
# ============================================================
@dataclass
class Config:
    data_dir: Path = Path(__file__).resolve().parent
    input_file: Path = data_dir / "data" / "processed_data.csv"
    output_dir: Path = data_dir / "output"
    model_dir: Path = output_dir / "models"
    result_dir: Path = output_dir / "results"
    log_file: Path = output_dir / "training.log"

    target_col: str = "lgC"
    random_seed: int = 42

    # Inner CV: LeaveOneGroupOut (7-fold) for more stable RFECV
    inner_cv_n_splits: Optional[int] = None  # None = LeaveOneGroupOut

    # RFECV
    rfecv_min_features: int = 2
    rfecv_step: int = 1

    # Hyperparameter search
    svr_n_iter: int = 20       # RandomizedSearchCV iterations
    xgb_n_estimators: int = 200
    rf_n_estimators: int = 200

    # Bootstrap
    bootstrap_n: int = 1000    # for metric CIs
    bootstrap_pi_n: int = 50   # for M3 prediction intervals (per fold)

    # Plotting
    fig_dpi: int = 150


cfg = Config()
cfg.model_dir.mkdir(parents=True, exist_ok=True)
cfg.result_dir.mkdir(parents=True, exist_ok=True)

# ============================================================
# Logging
# ============================================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.FileHandler(cfg.log_file, mode="w", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)

plt.rcParams.update({
    "figure.dpi": cfg.fig_dpi, "font.size": 10,
    "axes.titlesize": 12, "axes.labelsize": 10,
    "savefig.bbox": "tight",
})


# ============================================================
# Utility
# ============================================================
def _build_inner_cv(X, y, groups):
    """Inner CV: LeaveOneGroupOut for maximal stability per fold."""
    return list(LeaveOneGroupOut().split(X, y, groups=groups))


def _log_array_stats(name, arr):
    log.info(f"  {name}: mean={np.mean(arr):.4f}, std={np.std(arr):.4f}, "
             f"min={np.min(arr):.4f}, max={np.max(arr):.4f}")


# ============================================================
# Model builders
# ============================================================
def build_m1():
    """PLSR with single Imax feature (baseline)."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("plsr", PLSRegression(n_components=1)),
    ])


def build_m2(n_features):
    """PLSR + GridSearchCV over n_components."""
    max_n = min(n_features, 10)
    return GridSearchCV(
        Pipeline([("scaler", StandardScaler()), ("plsr", PLSRegression())]),
        {"plsr__n_components": list(range(1, max_n + 1))},
        cv=5, scoring="neg_root_mean_squared_error", n_jobs=1,
    )


def build_m3(cv_splits):
    """SVR + RandomizedSearchCV with log-uniform sampling."""
    from scipy.stats import loguniform
    return RandomizedSearchCV(
        Pipeline([("scaler", StandardScaler()), ("svr", SVR(kernel="rbf"))]),
        {"svr__C": loguniform(1e-2, 1e2), "svr__gamma": loguniform(1e-3, 1e0)},
        n_iter=cfg.svr_n_iter, cv=cv_splits,
        scoring="neg_root_mean_squared_error", n_jobs=1,
        random_state=cfg.random_seed,
    )


def build_m4(cv_splits):
    """XGBoost + GridSearchCV."""
    return GridSearchCV(
        Pipeline([("scaler", StandardScaler()), (
            "xgb", xgb.XGBRegressor(objective="reg:squarederror",
                                    n_estimators=cfg.xgb_n_estimators,
                                    random_state=cfg.random_seed, verbosity=0)
        )]),
        {"xgb__max_depth": [3, 4, 5, 6],
         "xgb__learning_rate": [0.01, 0.05, 0.1, 0.2]},
        cv=cv_splits, scoring="neg_root_mean_squared_error", n_jobs=1,
    )


def build_m5():
    """GPR with Matern(nu=1.5) + WhiteKernel."""
    kernel = Matern(length_scale=1.0, length_scale_bounds=(1e-2, 1e2), nu=1.5) \
             + WhiteKernel(noise_level=0.1, noise_level_bounds=(1e-4, 1e1))
    return Pipeline([
        ("scaler", StandardScaler()),
        ("gpr", GaussianProcessRegressor(kernel=kernel,
                                         n_restarts_optimizer=5,
                                         random_state=cfg.random_seed)),
    ])


def build_m6(cv_splits):
    """Random Forest + GridSearchCV (added baseline)."""
    return GridSearchCV(
        Pipeline([("scaler", StandardScaler()), (
            "rf", RandomForestRegressor(n_estimators=cfg.rf_n_estimators,
                                        random_state=cfg.random_seed)
        )]),
        {"rf__max_depth": [3, 5, 8, None],
         "rf__min_samples_leaf": [1, 3, 5]},
        cv=cv_splits, scoring="neg_root_mean_squared_error", n_jobs=1,
    )


def build_m7():
    """Multiple Linear Regression (MLR) — simplest multi-feature linear baseline."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LinearRegression()),
    ])


MODEL_REGISTRY = {
    "M1": build_m1, "M2": build_m2, "M3": build_m3,
    "M4": build_m4, "M5": build_m5, "M6": build_m6,
    "M7": build_m7,
}
MODEL_NAMES = list(MODEL_REGISTRY.keys())


# ============================================================
# Inner RFECV
# ============================================================
def run_rfecv(X_train, y_train, train_groups, fold_idx, feature_cols):
    """Run RFECV on outer-train set with LeaveOneGroupOut inner CV."""
    cv_splits = _build_inner_cv(X_train, y_train, train_groups)
    n_inner = len(cv_splits)
    log.info(f"  Fold {fold_idx}: inner CV with {n_inner} leave-one-group-out splits")

    estimator = xgb.XGBRegressor(
        objective="reg:squarederror", n_estimators=100,
        random_state=cfg.random_seed, verbosity=0,
    )
    rfecv = RFECV(
        estimator=estimator, step=cfg.rfecv_step, cv=cv_splits,
        scoring="neg_root_mean_squared_error",
        min_features_to_select=cfg.rfecv_min_features, n_jobs=1,
    )
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)
    rfecv.fit(X_scaled, y_train)

    selected = [f for f, m in zip(feature_cols, rfecv.support_) if m]
    log.info(f"  Fold {fold_idx}: RFECV selected n={rfecv.n_features_} -> {selected}")

    joblib.dump({"selected_features": selected, "rfecv": rfecv},
                cfg.model_dir / f"rfecv_fold{fold_idx}.joblib")
    return selected, rfecv


# ============================================================
# Single-model train & predict
# ============================================================
def train_and_predict(name, X_train, y_train, X_test, y_test,
                      rfecv_selected, inner_cv_splits, feature_cols):
    """Train one model and return predictions + residuals."""
    if name == "M1":
        sel_X_train = X_train[["Imax"]].values
        sel_X_test  = X_test[["Imax"]].values
    else:
        sel_X_train = X_train[rfecv_selected].values
        sel_X_test  = X_test[rfecv_selected].values

    # Build
    if name == "M1":
        model = build_m1()
    elif name == "M2":
        model = build_m2(sel_X_train.shape[1])
    elif name == "M3":
        model = build_m3(inner_cv_splits)
    elif name == "M4":
        model = build_m4(inner_cv_splits)
    elif name == "M5":
        model = build_m5()
    elif name == "M6":
        model = build_m6(inner_cv_splits)
    elif name == "M7":
        model = build_m7()

    model.fit(sel_X_train, y_train.ravel() if hasattr(y_train, 'ravel') else y_train)
    y_pred = model.predict(sel_X_test).ravel()

    # Best params
    if hasattr(model, "best_params_"):
        best_params = model.best_params_
    elif name == "M1":
        best_params = {"n_components": 1}
    elif name == "M7":
        best_params = {"model": "OLS (ordinary least squares)"}
    else:
        best_params = {"kernel": "Matern(nu=1.5)+WhiteKernel"}

    return y_pred, best_params


# ============================================================
# Bootstrap prediction intervals for M3 (SVR)
# ============================================================
def bootstrap_predictions_svr(X_train, y_train, X_test, rfecv_selected):
    """Bootstrap SVR training n times, return 2.5% & 97.5% percentiles."""
    if "M1" == "M1":  # Only for multi-feature models
        sel_X_train = X_train[rfecv_selected].values
        sel_X_test  = X_test[rfecv_selected].values
    else:
        sel_X_train = X_train[rfecv_selected].values
        sel_X_test  = X_test[rfecv_selected].values

    n_train = len(sel_X_train)
    preds = np.zeros((cfg.bootstrap_pi_n, len(sel_X_test)))

    rng = np.random.RandomState(cfg.random_seed)
    for i in range(cfg.bootstrap_pi_n):
        idx = rng.choice(n_train, size=n_train, replace=True)
        Xb, yb = sel_X_train[idx], y_train.ravel()[idx]

        scaler = StandardScaler()
        Xb_s = scaler.fit_transform(Xb)
        Xt_s = scaler.transform(sel_X_test)

        svr = SVR(kernel="rbf", C=10, gamma=0.1)
        svr.fit(Xb_s, yb)
        preds[i] = svr.predict(Xt_s)

    lo = np.percentile(preds, 2.5, axis=0)
    hi = np.percentile(preds, 97.5, axis=0)
    return lo, hi


# ============================================================
# Nested LOGO-CV
# ============================================================
def nested_logo_cv(df, feature_cols):
    """Execute full nested leave-one-concentration-out CV with 6 models."""
    X = df[feature_cols].copy()
    y = df[cfg.target_col].copy()
    groups = df[cfg.target_col].values

    unique_groups = np.unique(groups)
    n_outer = len(unique_groups)
    log.info(f"Outer LOGO-CV: {n_outer} folds (lgC = {sorted(unique_groups)})")

    logo = LeaveOneGroupOut()

    all_results = {
        m: {"y_true": [], "y_pred": [], "residuals": [],
            "best_params": [], "fold_rmses": []}
        for m in MODEL_NAMES
    }
    all_results["M3"]["y_lo"] = []
    all_results["M3"]["y_hi"] = []
    rfecv_history = {}
    rfecv_cv_errors = []

    t_start = time.time()

    for fold_idx, (train_idx, test_idx) in enumerate(logo.split(X, y, groups), 1):
        test_group = unique_groups[fold_idx - 1]
        X_train_raw, X_test_raw = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        train_groups = groups[train_idx]

        log.info(f"{'='*50}")
        log.info(f"Fold {fold_idx}/{n_outer}: test lgC={test_group}, "
                 f"train={len(y_train)} samples ({len(np.unique(train_groups))} conc), "
                 f"test={len(y_test)} samples")

        # --- Inner RFECV ---
        selected, rfecv = run_rfecv(
            X_train_raw, y_train, train_groups, fold_idx, feature_cols)
        rfecv_history[fold_idx] = selected

        n_init = len(feature_cols)
        n_min = rfecv.min_features_to_select
        rfecv_cv_errors.append({
            "fold": fold_idx,
            "n_features": list(range(n_init, n_min - 1, -1)),
            "cv_means": list(rfecv.cv_results_["mean_test_score"]),
            "selected_n": rfecv.n_features_,
        })

        inner_cv_splits = _build_inner_cv(
            X_train_raw[selected], y_train, train_groups)

        # --- Train & Predict all 6 models ---
        for model_name in MODEL_NAMES:
            t0 = time.time()
            y_pred, best_params = train_and_predict(
                model_name, X_train_raw, y_train, X_test_raw, y_test,
                selected, inner_cv_splits, feature_cols)
            dt = time.time() - t0

            residuals = y_test.values.ravel() - y_pred
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))

            all_results[model_name]["y_true"].extend(y_test.values.ravel())
            all_results[model_name]["y_pred"].extend(y_pred)
            all_results[model_name]["residuals"].extend(residuals)
            all_results[model_name]["best_params"].append(best_params)
            all_results[model_name]["fold_rmses"].append(rmse)

            log.info(f"  [{model_name}] RMSE={rmse:.4f} ({dt:.1f}s) "
                     f"params={best_params}")

        # --- Bootstrap prediction intervals for M3 ---
        lo, hi = bootstrap_predictions_svr(
            X_train_raw, y_train, X_test_raw, selected)
        all_results["M3"]["y_lo"].extend(lo)
        all_results["M3"]["y_hi"].extend(hi)

    elapsed = time.time() - t_start
    log.info(f"LOGO-CV complete in {elapsed:.0f}s ({elapsed/60:.1f} min)")

    # Save
    joblib.dump(all_results, cfg.model_dir / "all_results.joblib")
    joblib.dump(rfecv_history, cfg.model_dir / "rfecv_history.joblib")
    joblib.dump(rfecv_cv_errors, cfg.model_dir / "rfecv_cv_errors.joblib")

    return all_results, rfecv_history, rfecv_cv_errors


# ============================================================
# Evaluation
# ============================================================
def evaluate_all_models(all_results):
    """Compute R2, RMSE, MAE with bootstrap 95% CIs."""
    log.info(f"\n{'='*50}\nModel Evaluation\n{'='*50}")
    summary = []

    for name in MODEL_NAMES:
        res = all_results[name]
        y_true = np.array(res["y_true"])
        y_pred = np.array(res["y_pred"])

        r2 = r2_score(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mae = mean_absolute_error(y_true, y_pred)

        # Bootstrap CIs
        rng = np.random.RandomState(cfg.random_seed)
        r2s, rmses, maes = [], [], []
        n = len(y_true)
        for _ in range(cfg.bootstrap_n):
            idx = rng.choice(n, size=n, replace=True)
            r2s.append(r2_score(y_true[idx], y_pred[idx]))
            rmses.append(np.sqrt(mean_squared_error(y_true[idx], y_pred[idx])))
            maes.append(mean_absolute_error(y_true[idx], y_pred[idx]))

        r2_ci = (np.percentile(r2s, 2.5), np.percentile(r2s, 97.5))
        rmse_ci = (np.percentile(rmses, 2.5), np.percentile(rmses, 97.5))

        # Per-concentration
        unique_lgc = np.unique(y_true)
        fold_rmses = []
        for lg in unique_lgc:
            mask = y_true == lg
            if mask.sum() > 0:
                fold_rmses.append(
                    np.sqrt(mean_squared_error(y_true[mask], y_pred[mask])))

        log.info(f"{name}: R2={r2:.4f} [{r2_ci[0]:.4f}, {r2_ci[1]:.4f}], "
                 f"RMSE={rmse:.4f} [{rmse_ci[0]:.4f}, {rmse_ci[1]:.4f}], "
                 f"MAE={mae:.4f}")
        log.info(f"     RMSE per conc: {np.mean(fold_rmses):.4f} +/- "
                 f"{np.std(fold_rmses, ddof=1):.4f}")

        summary.append({
            "Model": name,
            "R2": round(r2, 4),
            "R2_CI_low": round(r2_ci[0], 4),
            "R2_CI_high": round(r2_ci[1], 4),
            "RMSE": round(rmse, 4),
            "RMSE_CI_low": round(rmse_ci[0], 4),
            "RMSE_CI_high": round(rmse_ci[1], 4),
            "MAE": round(mae, 4),
            "RMSE_per_conc_mean": round(np.mean(fold_rmses), 4),
            "RMSE_per_conc_std": round(np.std(fold_rmses, ddof=1), 4),
        })

    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(cfg.result_dir / "model_comparison.csv", index=False)

    # JSON output
    with open(cfg.result_dir / "model_comparison.json", "w") as f:
        json.dump(summary, f, indent=2)

    log.info(f"Saved -> {cfg.result_dir / 'model_comparison.csv'}")
    return summary_df


# ============================================================
# Statistical tests: Paired T, Friedman + Nemenyi
# ============================================================
def run_statistical_tests(all_results):
    """Paired T-test (M1 vs M3), Friedman + Nemenyi post-hoc."""
    log.info(f"\n{'='*50}\nStatistical Tests\n{'='*50}")

    # --- Paired T-test: M1 vs M3 (the REAL comparison) ---
    r_m1 = np.abs(all_results["M1"]["residuals"])
    r_m3 = np.abs(all_results["M3"]["residuals"])

    t_stat, p_val = stats.ttest_rel(r_m1, r_m3)
    log.info(f"Paired T-test: M1 (single-peak) vs M3 (SVR multi-feature)")
    log.info(f"  M1 mean |residual|: {r_m1.mean():.4f} +/- {r_m1.std():.4f}")
    log.info(f"  M3 mean |residual|: {r_m3.mean():.4f} +/- {r_m3.std():.4f}")
    log.info(f"  t = {t_stat:.4f}, p = {p_val:.6f} "
             f"{'*** SIGNIFICANT' if p_val < 0.05 else 'n.s.'}")

    # Also M1 vs M4 (original doc request)
    r_m4 = np.abs(all_results["M4"]["residuals"])
    t_m4, p_m4 = stats.ttest_rel(r_m1, r_m4)
    log.info(f"Paired T-test: M1 vs M4 (XGBoost)")
    log.info(f"  t = {t_m4:.4f}, p = {p_m4:.6f}")

    # M1 vs M7 (single-peak vs MLR multi-feature)
    r_m7 = np.abs(all_results["M7"]["residuals"])
    t_m7, p_m7 = stats.ttest_rel(r_m1, r_m7)
    log.info(f"Paired T-test: M1 (single-peak) vs M7 (MLR multi-feature)")
    log.info(f"  M7 mean |residual|: {r_m7.mean():.4f} +/- {r_m7.std():.4f}")
    log.info(f"  t = {t_m7:.4f}, p = {p_m7:.6f} "
             f"{'*** SIGNIFICANT' if p_m7 < 0.05 else 'n.s.'}")

    # M2 vs M7 (PLSR-multi vs MLR-multi — linear model comparison)
    r_m2 = np.abs(all_results["M2"]["residuals"])
    t_m2_m7, p_m2_m7 = stats.ttest_rel(r_m2, r_m7)
    log.info(f"Paired T-test: M2 (PLSR-multi) vs M7 (MLR-multi)")
    log.info(f"  M2 mean |residual|: {r_m2.mean():.4f}, M7 mean |residual|: {r_m7.mean():.4f}")
    log.info(f"  t = {t_m2_m7:.4f}, p = {p_m2_m7:.6f} "
             f"{'*** SIGNIFICANT' if p_m2_m7 < 0.05 else 'n.s.'}")

    with open(cfg.result_dir / "ttest_results.txt", "w") as f:
        f.write(f"M1 vs M3: t={t_stat:.4f}, p={p_val:.6f}\n")
        f.write(f"M1 vs M4: t={t_m4:.4f}, p={p_m4:.6f}\n")
        f.write(f"M1 vs M7: t={t_m7:.4f}, p={p_m7:.6f}\n")
        f.write(f"M2 vs M7: t={t_m2_m7:.4f}, p={p_m2_m7:.6f}\n")

    # --- Friedman test ---
    # Rank models per sample (1=best=lowest |error|)
    abs_errors = {}
    for m in MODEL_NAMES:
        abs_errors[m] = np.abs(all_results[m]["residuals"])

    n_samples = len(abs_errors["M1"])
    ranks = np.zeros((len(MODEL_NAMES), n_samples))
    for i in range(n_samples):
        sample_errors = [abs_errors[m][i] for m in MODEL_NAMES]
        # argsort of argsort gives ranks (0-based, so +1)
        order = np.argsort(sample_errors)
        rank_vec = np.zeros(len(MODEL_NAMES))
        for r, idx in enumerate(order):
            rank_vec[idx] = r + 1
        ranks[:, i] = rank_vec

    mean_ranks = ranks.mean(axis=1)
    friedman_stat, friedman_p = friedmanchisquare(*[abs_errors[m] for m in MODEL_NAMES])

    log.info(f"\nFriedman test ({len(MODEL_NAMES)} models, {n_samples} samples):")
    for i, m in enumerate(MODEL_NAMES):
        log.info(f"  {m}: mean rank = {mean_ranks[i]:.2f}")
    log.info(f"  chi2 = {friedman_stat:.4f}, p = {friedman_p:.6f} "
             f"{'*** SIGNIFICANT' if friedman_p < 0.05 else 'n.s.'}")

    # --- Nemenyi post-hoc ---
    k = len(MODEL_NAMES)
    # Critical difference at alpha=0.05
    # CD = q_alpha * sqrt(k*(k+1) / (6*N))
    # q_alpha for k=7, df=inf at alpha=0.05 is approx 2.949
    q_alpha = 2.949  # studentized range critical value for k=7, alpha=0.05
    cd = q_alpha * np.sqrt(k * (k + 1) / (6 * n_samples))

    log.info(f"\nNemenyi post-hoc (CD = {cd:.3f} at alpha=0.05):")
    log.info(f"  Mean rank difference > {cd:.3f} => significant")

    # Pairwise comparisons
    significant_pairs = []
    for i in range(k):
        for j in range(i + 1, k):
            diff = abs(mean_ranks[i] - mean_ranks[j])
            sig = "***" if diff > cd else ""
            if sig:
                significant_pairs.append(
                    (MODEL_NAMES[i], MODEL_NAMES[j], diff, sig))
            log.info(f"  {MODEL_NAMES[i]:3s} vs {MODEL_NAMES[j]:3s}: "
                     f"|diff| = {diff:.3f} {sig}")

    # Save
    with open(cfg.result_dir / "friedman_nemenyi.json", "w") as f:
        json.dump({
            "friedman_statistic": float(friedman_stat),
            "friedman_p": float(friedman_p),
            "nemenyi_CD": float(cd),
            "mean_ranks": {m: float(mean_ranks[i])
                           for i, m in enumerate(MODEL_NAMES)},
            "significant_pairs": [(a, b) for a, b, _, _ in significant_pairs],
        }, f, indent=2)

    return friedman_stat, friedman_p, cd, mean_ranks


# ============================================================
# Figure 3: RFECV curve
# ============================================================
def plot_rfecv_curve(rfecv_cv_errors, n_features_total, output_path):
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(rfecv_cv_errors)))
    for i, entry in enumerate(rfecv_cv_errors):
        n_feat = entry["n_features"]
        cv_means = -np.array(entry["cv_means"])
        ax.plot(n_feat, cv_means, "o-", color=colors[i],
                label=f"Fold {entry['fold']} (best={entry['selected_n']})",
                markersize=4, linewidth=1.2)
        best_idx = n_feat.index(entry["selected_n"])
        ax.scatter(entry["selected_n"], cv_means[best_idx],
                   color=colors[i], s=60, zorder=5, edgecolors="k", linewidth=0.5)
    ax.set_xlabel("Number of Features Selected")
    ax.set_ylabel("Inner CV RMSE (LeaveOneGroupOut)")
    ax.set_title("RFECV: CV Error vs Number of Features\n"
                 "(Inner LOOCV within each LOGO fold)")
    ax.legend(fontsize=7, loc="upper right", ncol=2)
    ax.set_xticks(range(2, n_features_total + 1))
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    log.info(f"[Fig3] RFECV curve -> {output_path}")


# ============================================================
# Figure 4: Prediction scatter (M1 vs M3 vs M6)
# ============================================================
def plot_prediction_scatter(all_results, output_path):
    fig, axes = plt.subplots(2, 2, figsize=(13, 12))
    for ax, (name, color, marker) in zip(axes.flatten(), [
        ("M1", "#E74C3C", "o"),
        ("M3", "#3498DB", "s"),
        ("M7", "#F39C12", "D"),
        ("M6", "#2ECC71", "^"),
    ]):
        y_true = np.array(all_results[name]["y_true"])
        y_pred = np.array(all_results[name]["y_pred"])
        r2 = r2_score(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        ax.scatter(y_true, y_pred, c=color, alpha=0.7, edgecolors="k",
                   linewidth=0.3, s=40, marker=marker)
        lims = [min(y_true) - 0.5, max(y_true) + 0.5]
        ax.plot(lims, lims, "k--", linewidth=1, alpha=0.7, label="y=x")
        ax.set_xlim(lims); ax.set_ylim(lims)
        ax.set_xlabel("True lgC"); ax.set_ylabel("Predicted lgC")
        ax.set_title(f"{name}\nR2={r2:.4f}  RMSE={rmse:.4f}")
        ax.legend(fontsize=8); ax.grid(True, alpha=0.3); ax.set_aspect("equal")
    fig.suptitle("Prediction: M1 (Single-Peak) vs M3 (SVR) vs M7 (MLR) vs M6 (RF)",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    log.info(f"[Fig4] Prediction scatter -> {output_path}")


# ============================================================
# Figure 5: Residual bar chart (M1 vs M3 vs M6 across 8 conc)
# ============================================================
def plot_residual_bar(all_results, output_path):
    y_true_all = np.array(all_results["M1"]["y_true"])
    unique_lgc = np.unique(y_true_all)
    m1_err = np.abs(all_results["M1"]["residuals"])
    m3_err = np.abs(all_results["M3"]["residuals"])
    m6_err = np.abs(all_results["M6"]["residuals"])
    m7_err = np.abs(all_results["M7"]["residuals"])

    m1_means, m3_means, m6_means, m7_means = [], [], [], []
    m1_stds, m3_stds, m6_stds, m7_stds = [], [], [], []
    labels = []
    for lg in sorted(unique_lgc):
        mask = y_true_all == lg
        m1_means.append(m1_err[mask].mean()); m1_stds.append(m1_err[mask].std())
        m3_means.append(m3_err[mask].mean()); m3_stds.append(m3_err[mask].std())
        m6_means.append(m6_err[mask].mean()); m6_stds.append(m6_err[mask].std())
        m7_means.append(m7_err[mask].mean()); m7_stds.append(m7_err[mask].std())
        labels.append(f"{lg:.1f}")

    x = np.arange(len(labels)); width = 0.2
    fig, ax = plt.subplots(figsize=(13, 6))
    ax.bar(x - 1.5 * width, m1_means, width, yerr=m1_stds,
           label="M1 (Single-Peak PLSR)", color="#E74C3C",
           alpha=0.85, edgecolor="k", linewidth=0.5, capsize=3)
    ax.bar(x - 0.5 * width, m3_means, width, yerr=m3_stds,
           label="M3 (SVR Multi-Feature)", color="#3498DB",
           alpha=0.85, edgecolor="k", linewidth=0.5, capsize=3)
    ax.bar(x + 0.5 * width, m7_means, width, yerr=m7_stds,
           label="M7 (MLR Multi-Feature)", color="#F39C12",
           alpha=0.85, edgecolor="k", linewidth=0.5, capsize=3)
    ax.bar(x + 1.5 * width, m6_means, width, yerr=m6_stds,
           label="M6 (Random Forest)", color="#2ECC71",
           alpha=0.85, edgecolor="k", linewidth=0.5, capsize=3)
    ax.set_xlabel("lgC (Concentration Group)")
    ax.set_ylabel("Mean Absolute Error")
    ax.set_title("Residual Comparison Across Concentration Groups")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.legend(fontsize=8, loc="upper left"); ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    log.info(f"[Fig5] Residual bar -> {output_path}")


# ============================================================
# Figure 6: M3 prediction with bootstrap 95% CI
# ============================================================
def plot_m3_confidence(all_results, output_path):
    y_true = np.array(all_results["M3"]["y_true"])
    y_pred = np.array(all_results["M3"]["y_pred"])
    y_lo = np.array(all_results["M3"]["y_lo"])
    y_hi = np.array(all_results["M3"]["y_hi"])

    sort_idx = np.argsort(y_true)
    fig, ax = plt.subplots(figsize=(10, 5))
    x_idx = np.arange(len(y_true))
    ax.plot(x_idx, y_true[sort_idx], "ko", markersize=4, label="True lgC", zorder=3)
    ax.plot(x_idx, y_pred[sort_idx], "b-", linewidth=1.2, label="M3 Prediction", zorder=2)
    ax.fill_between(x_idx, y_lo[sort_idx], y_hi[sort_idx],
                    alpha=0.25, color="blue", label="95% Bootstrap PI")
    ax.set_xlabel("Sample Index (sorted by true lgC)")
    ax.set_ylabel("lgC")
    ax.set_title("M3 (SVR) Predictions with 95% Bootstrap Prediction Intervals")
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    log.info(f"[Fig6] M3 bootstrap PI -> {output_path}")


# ============================================================
# Main
# ============================================================
def main():
    log.info("=" * 55)
    log.info("ECL-ML-Multifeature: Nested LOGO-CV Training")
    log.info("=" * 55)
    log.info(f"Features: 8 original ECL kinetics features")
    log.info(f"Models: M1(PLSR-Imax) M2(PLSR-multi) M3(SVR) M4(XGBoost) M5(GPR) M6(RF) M7(MLR)")
    log.info(f"Inner CV: LeaveOneGroupOut | SVR: RandomizedSearch | GPR: Matern")
    log.info(f"Stats: Paired T-test + Friedman + Nemenyi + Bootstrap CIs")
    log.info(f"Log: {cfg.log_file}")

    # Load
    df = pd.read_csv(cfg.input_file)
    # Original 8 ECL kinetics features
    FEATURE_COLS = ["Imax","trise","tdecay","tpeak","RiseSlope","DecaySlope","FWHM","AUC"]
    feature_cols = [c for c in FEATURE_COLS if c in df.columns]
    log.info(f"\n[LOAD] {cfg.input_file.name}: {df.shape}, "
             f"{len(feature_cols)} features")
    log.info(f"Features: {feature_cols}")

    # Nested LOGO-CV
    all_results, rfecv_history, rfecv_cv_errors = nested_logo_cv(df, feature_cols)

    # RFECV history
    log.info(f"\n{'='*50}\nRFECV Feature Selection History\n{'='*50}")
    for fold, feats in rfecv_history.items():
        log.info(f"  Fold {fold}: {feats}")

    # Evaluate
    evaluate_all_models(all_results)

    # Statistical tests
    run_statistical_tests(all_results)

    # --- Figures ---
    log.info(f"\n{'='*50}\nGenerating Figures\n{'='*50}")

    plot_rfecv_curve(rfecv_cv_errors, len(feature_cols),
                     cfg.result_dir / "rfecv_curve.png")
    plot_prediction_scatter(all_results,
                            cfg.result_dir / "prediction_scatter.png")
    plot_residual_bar(all_results,
                      cfg.result_dir / "residual_bar.png")
    plot_m3_confidence(all_results,
                       cfg.result_dir / "m3_bootstrap_pi.png")

    log.info(f"\n{'='*55}")
    log.info(f"Training complete!")
    log.info(f"Results: {cfg.result_dir}")
    log.info(f"Models:  {cfg.model_dir}")
    log.info(f"Log:    {cfg.log_file}")
    log.info(f"{'='*55}")


if __name__ == "__main__":
    main()
