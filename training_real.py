"""
ECL-ML-Multifeature --- Real Sample Prediction (v3)
=====================================================
Single-feature (Imax only), 4 models (LR, SVR, RF, GPR).
Pipeline:
  1. Stratified 7:3 train/test split
  2. GridSearchCV on training set (5-fold)
  3. Evaluate on test set (R2, RMSE, MAE, Friedman)
  4. Select best model → predict real samples → recovery & RSD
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
from scipy.stats import friedmanchisquare

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import (
    train_test_split, KFold, GridSearchCV, RandomizedSearchCV
)
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")

# ============================================================
# Config
# ============================================================
DATA_DIR = Path(__file__).resolve().parent
TRAIN_FILE = DATA_DIR / "data" / "ECL_features.csv"
REAL_FILE = DATA_DIR / "data" / "ECL_feature_real.csv"
OUTPUT_DIR = DATA_DIR / "output_real"
RESULT_DIR = OUTPUT_DIR / "results"
MODEL_DIR = OUTPUT_DIR / "models"
for d in [RESULT_DIR, MODEL_DIR]:
    d.mkdir(parents=True, exist_ok=True)

FEATURE = "Imax"
TARGET = "lgC"
RANDOM_SEED = 42
TRAIN_RATIO = 0.7

plt.rcParams.update({"figure.dpi": 150, "savefig.bbox": "tight"})
np.random.seed(RANDOM_SEED)


# ============================================================
# 1. Load & Split
# ============================================================
def load_and_split():
    df = pd.read_csv(TRAIN_FILE)
    print(f"[LOAD] {TRAIN_FILE.name}: {df.shape[0]} samples")

    train_idx, test_idx = [], []
    for conc in sorted(df[TARGET].unique()):
        conc_idx = np.where(df[TARGET].values == conc)[0]
        tr, te = train_test_split(conc_idx, train_size=TRAIN_RATIO, random_state=RANDOM_SEED)
        train_idx.extend(tr); test_idx.extend(te)

    X_tr = df[[FEATURE]].iloc[train_idx].values
    y_tr = df[TARGET].iloc[train_idx].values
    X_te = df[[FEATURE]].iloc[test_idx].values
    y_te = df[TARGET].iloc[test_idx].values

    print(f"[SPLIT] Train: {len(y_tr)}, Test: {len(y_te)}")
    return X_tr, y_tr, X_te, y_te


# ============================================================
# 2. Train 4 models with GridSearch
# ============================================================
def train_models(X_tr, y_tr):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_tr)
    cv = KFold(5, shuffle=True, random_state=RANDOM_SEED)

    models = {}
    print(f"\n[Train] 4 models on {len(y_tr)} samples (Imax only)")

    # --- LR ---
    t0 = time.time()
    lr = LinearRegression().fit(X_scaled, y_tr)
    models["LR"] = {"model": lr, "params": "OLS"}
    print(f"  LR:              fitted ({time.time()-t0:.1f}s)")

    # --- SVR ---
    t0 = time.time()
    from scipy.stats import loguniform
    svr_gs = RandomizedSearchCV(
        SVR(kernel="rbf"), {"C": loguniform(1e-2, 1e2), "gamma": loguniform(1e-3, 1e0)},
        n_iter=30, cv=cv, scoring="neg_root_mean_squared_error",
        random_state=RANDOM_SEED
    ).fit(X_scaled, y_tr)
    models["SVR"] = {"model": svr_gs.best_estimator_, "params": svr_gs.best_params_}
    print(f"  SVR:             C={svr_gs.best_params_['C']:.3f}, "
          f"gamma={svr_gs.best_params_['gamma']:.4f} ({time.time()-t0:.1f}s)")

    # --- RF ---
    t0 = time.time()
    rf_gs = GridSearchCV(
        RandomForestRegressor(n_estimators=200, random_state=RANDOM_SEED),
        {"max_depth": [3, 5, 8, None], "min_samples_leaf": [1, 3, 5]},
        cv=cv, scoring="neg_root_mean_squared_error"
    ).fit(X_scaled, y_tr)
    models["RF"] = {"model": rf_gs.best_estimator_, "params": rf_gs.best_params_}
    print(f"  RF:              max_depth={rf_gs.best_params_['max_depth']}, "
          f"min_samples_leaf={rf_gs.best_params_['min_samples_leaf']} ({time.time()-t0:.1f}s)")

    # --- GPR ---
    t0 = time.time()
    kernel = RBF(length_scale=1.0, length_scale_bounds=(1e-2, 1e2)) \
             + WhiteKernel(noise_level=0.5, noise_level_bounds=(1e-4, 1e1))
    gpr = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=5,
                                   random_state=RANDOM_SEED).fit(X_scaled, y_tr)
    models["GPR"] = {"model": gpr, "params": f"kernel={gpr.kernel_}"}
    print(f"  GPR:             kernel optimized ({time.time()-t0:.1f}s)")

    return models, scaler


# ============================================================
# 3. Evaluate on test set
# ============================================================
def evaluate_on_test(models, scaler, X_te, y_te):
    X_scaled = scaler.transform(X_te)
    results = {}

    for name, entry in models.items():
        model = entry["model"]
        y_pred = model.predict(X_scaled).ravel()
        results[name] = {
            "y_true": y_te, "y_pred": y_pred,
            "residuals": y_te - y_pred,
            "R2": r2_score(y_te, y_pred),
            "RMSE": np.sqrt(mean_squared_error(y_te, y_pred)),
            "MAE": mean_absolute_error(y_te, y_pred),
            "params": entry["params"],
        }

    # Print summary
    print(f"\n[Test] {len(y_te)} samples")
    print(f"{'Model':<8s} {'R2':>8s} {'RMSE':>8s} {'MAE':>8s}")
    print("-" * 32)
    best_model = max(results, key=lambda k: results[k]["R2"])
    for name in ["LR", "SVR", "RF", "GPR"]:
        r = results[name]
        tag = " <-- BEST" if name == best_model else ""
        print(f"{name:<8s} {r['R2']:8.4f} {r['RMSE']:8.4f} {r['MAE']:8.4f}{tag}")

    return results, best_model


# ============================================================
# 4. Friedman test
# ============================================================
def friedman_test(results):
    names = ["LR", "SVR", "RF", "GPR"]
    abs_errors = {n: np.abs(results[n]["residuals"]) for n in names}
    n = len(abs_errors["LR"])

    ranks = np.zeros((4, n))
    for i in range(n):
        order = np.argsort([abs_errors[n][i] for n in names])
        for r, idx in enumerate(order):
            ranks[idx, i] = r + 1
    mean_ranks = ranks.mean(axis=1)

    chi2, p = friedmanchisquare(*[abs_errors[n] for n in names])

    k = 4
    q_a = 2.569
    cd = q_a * np.sqrt(k * (k + 1) / (6 * n))

    print(f"\n[Friedman] chi2={chi2:.2f}, p={p:.6f} {'***' if p < 0.05 else 'n.s.'}")
    print(f"  Nemenyi CD = {cd:.4f} (k=4)")
    for i, n in enumerate(names):
        print(f"  {n}: mean rank = {mean_ranks[i]:.3f}")

    sig_pairs = []
    for i in range(4):
        for j in range(i + 1, 4):
            diff = abs(mean_ranks[i] - mean_ranks[j])
            if diff > cd:
                sig_pairs.append((names[i], names[j], diff))
                print(f"    {names[i]} vs {names[j]}: diff={diff:.3f} ***")

    with open(RESULT_DIR / "friedman.json", "w") as f:
        json.dump({
            "chi2": float(chi2), "p": float(p), "CD": float(cd),
            "mean_ranks": {n: float(mean_ranks[i]) for i, n in enumerate(names)},
            "significant_pairs": [[a, b] for a, b, _ in sig_pairs],
        }, f, indent=2)

    return chi2, p, cd, mean_ranks


# ============================================================
# 5. Real sample prediction
# ============================================================
def predict_real_samples(models, scaler, best_model_name):
    """Apply ALL models to real samples, not just the best one."""
    df_real = pd.read_csv(REAL_FILE)
    X_real = df_real[[FEATURE]].values
    y_spiked = df_real["加标lgC"].values
    X_scaled = scaler.transform(X_real)

    all_preds = {}
    for name in ["LR", "SVR", "RF", "GPR"]:
        all_preds[name] = models[name]["model"].predict(X_scaled).ravel()

    # Build output table
    df_out = df_real.copy()
    for name in ["LR", "SVR", "RF", "GPR"]:
        df_out[f"Pred_{name}"] = all_preds[name]
        df_out[f"Recovery_{name}_pct"] = (np.power(10, all_preds[name]) / np.power(10, y_spiked)) * 100
        df_out[f"AbsErr_{name}"] = np.abs(all_preds[name] - y_spiked)

    print(f"\n[Real Samples] 24 samples, all 4 models")
    print(f"Best on test: {best_model_name} (R2-based)")

    # Per-concentration summary
    print(f"\n[Per-Concentration Recovery & RSD]")
    header = f"{'lgC':>6s} {'N':>3s}"
    for name in ["LR", "SVR", "RF", "GPR"]:
        header += f" {'Rec_'+name:>10s} {'RSD_'+name:>7s}"
    print(header)
    print("-" * (9 + 4 * 18))

    summary_all = []
    for conc in sorted(df_out["加标lgC"].unique()):
        sub = df_out[df_out["加标lgC"] == conc]
        row_data = {"lgC": conc, "N": len(sub)}
        for name in ["LR", "SVR", "RF", "GPR"]:
            rec = sub[f"Recovery_{name}_pct"]
            rec_mean = rec.mean()
            rsd = (rec.std(ddof=1) / rec_mean * 100) if rec_mean > 0 else 0
            mae_name = f"MAE_{name}"
            row_data[f"Recovery_{name}_mean"] = round(rec_mean, 1)
            row_data[f"RSD_{name}_pct"] = round(rsd, 2)
            row_data[mae_name] = round(sub[f"AbsErr_{name}"].mean(), 4)
        summary_all.append(row_data)

        print(f"{conc:>6.1f} {len(sub):>3d}", end="")
        for name in ["LR", "SVR", "RF", "GPR"]:
            print(f" {row_data[f'Recovery_{name}_mean']:>10.1f} {row_data[f'RSD_{name}_pct']:>7.2f}", end="")
        print()

    df_out.to_csv(RESULT_DIR / "real_prediction.csv", index=False, encoding="utf-8-sig")
    with open(RESULT_DIR / "real_summary.json", "w") as f:
        json.dump(summary_all, f, indent=2)

    return df_out, summary_all, all_preds


# ============================================================
# 6. Plots
# ============================================================
def plot_scatter(results, best_model):
    fig, axes = plt.subplots(2, 2, figsize=(12, 11))
    colors = {"LR": "#E74C3C", "SVR": "#3498DB", "RF": "#2ECC71", "GPR": "#9B59B6"}
    markers = {"LR": "o", "SVR": "s", "RF": "^", "GPR": "P"}
    for ax, name in zip(axes.flatten(), ["LR", "SVR", "RF", "GPR"]):
        r = results[name]
        ax.scatter(r["y_true"], r["y_pred"], c=colors[name], alpha=0.7,
                   edgecolors="k", linewidth=0.3, s=35, marker=markers[name])
        lims = [min(r["y_true"]) - 0.5, max(r["y_true"]) + 0.5]
        ax.plot(lims, lims, "k--", linewidth=1, alpha=0.6, label="y=x")
        ax.set_xlim(lims); ax.set_ylim(lims)
        ax.set_xlabel("True lgC"); ax.set_ylabel("Predicted lgC")
        title = f"{name}  R2={r['R2']:.4f}  RMSE={r['RMSE']:.4f}"
        if name == best_model: title += "  [BEST]"
        ax.set_title(title)
        ax.legend(fontsize=7); ax.grid(True, alpha=0.3); ax.set_aspect("equal")
    fig.suptitle("Test Set Predictions: Imax-Only Models", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(RESULT_DIR / "prediction_scatter.png")
    plt.close(fig)
    print("\n[Fig] prediction_scatter.png")


def plot_residual_bar(results):
    y_true = results["LR"]["y_true"]
    concs = sorted(np.unique(y_true))
    colors = {"LR": "#E74C3C", "SVR": "#3498DB", "RF": "#2ECC71", "GPR": "#9B59B6"}

    x = np.arange(len(concs)); width = 0.2
    fig, ax = plt.subplots(figsize=(12, 5))
    for i, name in enumerate(["LR", "SVR", "RF", "GPR"]):
        means, stds = [], []
        for c in concs:
            mask = np.abs(results[name]["y_true"] - c) < 0.01
            ae = np.abs(results[name]["residuals"][mask])
            means.append(ae.mean()); stds.append(ae.std())
        offset = (i - 1.5) * width
        ax.bar(x + offset, means, width, yerr=stds, label=name,
               color=colors[name], alpha=0.85, edgecolor="k", linewidth=0.5, capsize=2)
    ax.set_xlabel("lgC"); ax.set_ylabel("Mean Absolute Error")
    ax.set_title("Per-Concentration Test Set Error (Imax Only)")
    ax.set_xticks(x); ax.set_xticklabels([str(c) for c in concs])
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(RESULT_DIR / "residual_bar.png")
    plt.close(fig)
    print("[Fig] residual_bar.png")


def plot_recovery(df_real):
    """Recovery bar chart: all 4 models side-by-side per concentration."""
    concs = sorted(df_real["加标lgC"].unique())
    models_plot = ["LR", "SVR", "RF", "GPR"]
    colors = {"LR": "#E74C3C", "SVR": "#3498DB", "RF": "#2ECC71", "GPR": "#9B59B6"}

    x = np.arange(len(concs)); width = 0.2
    fig, ax = plt.subplots(figsize=(14, 6))
    for i, name in enumerate(models_plot):
        means, stds = [], []
        for c in concs:
            sub = df_real[df_real["加标lgC"] == c]
            rec = sub[f"Recovery_{name}_pct"]
            means.append(rec.mean())
            stds.append(rec.std(ddof=1))
        offset = (i - 1.5) * width
        ax.bar(x + offset, means, width, yerr=stds, label=name,
               color=colors[name], alpha=0.85, edgecolor="k", linewidth=0.5, capsize=2)
    ax.axhline(100, color="red", linestyle="--", linewidth=1.2, label="100% (ideal)")
    ax.set_xlabel("Spiked lgC"); ax.set_ylabel("Recovery (%)")
    ax.set_title("Real Sample Recovery: All 4 Models")
    ax.set_xticks(x); ax.set_xticklabels([str(c) for c in concs])
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(RESULT_DIR / "real_recovery.png")
    plt.close(fig)
    print("[Fig] real_recovery.png")


# ============================================================
# Main
# ============================================================
def main():
    print("=" * 60)
    print("ECL-ML v3: Single-Feature + Real Sample Prediction")
    print("Feature: Imax only | Models: LR, SVR, RF, GPR")
    print("=" * 60)

    # Step 1-2: Load & Train
    X_tr, y_tr, X_te, y_te = load_and_split()
    models, scaler = train_models(X_tr, y_tr)

    # Step 3: Evaluate
    results, best_model = evaluate_on_test(models, scaler, X_te, y_te)

    # Step 4: Friedman
    friedman_test(results)

    # Step 5: Real sample prediction (all models)
    df_real, summary, _ = predict_real_samples(models, scaler, best_model)

    # Step 6: Plots
    print(f"\n[Plots]")
    plot_scatter(results, best_model)
    plot_residual_bar(results)
    plot_recovery(df_real)

    # Save all
    joblib.dump({"models": models, "scaler": scaler, "results": results,
                 "best_model": best_model}, MODEL_DIR / "all.joblib")

    summary_df = pd.DataFrame([
        {"Model": n, "R2": r["R2"], "RMSE": r["RMSE"], "MAE": r["MAE"],
         "Best_Params": str(r["params"])}
        for n, r in results.items()
    ])
    summary_df.to_csv(RESULT_DIR / "model_comparison.csv", index=False)

    print(f"\n{'='*60}")
    print(f"Done. Best model: {best_model}")
    print(f"Output: {OUTPUT_DIR}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
