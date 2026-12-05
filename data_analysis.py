"""
ECL-ML-Multifeature --- Exploratory Data Analysis (v2)
=======================================================
Strictly "observe, do not filter" principle.
  - Spearman rank correlation heatmap (all features + lgC)
  - Scatter matrix of features vs lgC
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy.stats import spearmanr

# ============================================================
# Config
# ============================================================
DATA_DIR = Path(__file__).resolve().parent
INPUT_FILE = DATA_DIR / "data" / "processed_data.csv"
OUTPUT_DIR = DATA_DIR / "output" / "eda"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_COL = "lgC"

plt.rcParams.update({
    "figure.dpi": 150, "font.size": 10,
    "axes.titlesize": 12, "axes.labelsize": 10,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.1,
})


# ============================================================
# Load & discover features
# ============================================================
def load_data(filepath: Path):
    df = pd.read_csv(filepath)
    # Original 8 ECL kinetics features only
    ORIGINAL_8 = ["Imax","trise","tdecay","tpeak","RiseSlope","DecaySlope","FWHM","AUC"]
    feature_cols = [c for c in ORIGINAL_8 if c in df.columns]
    print(f"[LOAD] {filepath.name}: {df.shape[0]} rows, "
          f"{len(feature_cols)} features")
    return df, feature_cols


# ============================================================
# Figure 1: Spearman heatmap
# ============================================================
def plot_spearman_heatmap(df, feature_cols, output_path):
    cols = feature_cols + [TARGET_COL]
    rho = df[cols].corr(method="spearman")

    figsize = max(9, len(cols) * 0.7)
    fig, ax = plt.subplots(figsize=(figsize, figsize * 0.85))
    mask = np.triu(np.ones_like(rho, dtype=bool), k=1)
    cmap = sns.diverging_palette(240, 10, as_cmap=True)

    sns.heatmap(rho, mask=mask, annot=True, fmt=".2f", cmap=cmap,
                vmin=-1, vmax=1, center=0, square=True,
                linewidths=0.5, cbar_kws={"shrink": 0.8, "label": "Spearman rho"},
                annot_kws={"fontsize": 7}, ax=ax)
    ax.set_title(f"Spearman Rank Correlation Heatmap\n"
                 f"({len(feature_cols)} Features + lgC)",
                 fontsize=13, fontweight="bold", pad=15)
    plt.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    print(f"[Fig1] Spearman heatmap -> {output_path}")

    print("\nSpearman rho vs lgC (sorted by |rho|):")
    results = []
    for col in feature_cols:
        r, p = spearmanr(df[col], df[TARGET_COL])
        results.append((col, r, p))
    results.sort(key=lambda x: abs(x[1]), reverse=True)
    for col, r, p in results:
        stars = "***" if abs(r) > 0.9 else ("**" if abs(r) > 0.7 else
                ("*" if abs(r) > 0.4 else ""))
        print(f"  {col:>18s}: rho = {r:+.4f}  p = {p:.2e} {stars}")


# ============================================================
# Figure 2: Scatter matrix (top 12 features by |rho|)
# ============================================================
def plot_scatter_matrix(df, feature_cols, output_path):
    # Pick top features by Spearman |rho|, max 12 for readability
    ranked = []
    for col in feature_cols:
        r, _ = spearmanr(df[col], df[TARGET_COL])
        ranked.append((col, abs(r)))
    ranked.sort(key=lambda x: x[1], reverse=True)
    plot_feats = [c for c, _ in ranked[:12]]

    n = len(plot_feats)
    n_cols = 4
    n_rows = int(np.ceil(n / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 3.2 * n_rows))
    axes = axes.flatten() if n > 1 else [axes]

    for i, feat in enumerate(plot_feats):
        ax = axes[i]
        ax.scatter(df[feat], df[TARGET_COL], c=df[TARGET_COL],
                   cmap="viridis", alpha=0.7, edgecolors="k",
                   linewidth=0.3, s=35)
        ax.set_xlabel(feat, fontsize=8)
        ax.set_ylabel("lgC", fontsize=8)

        # Quadratic trend
        try:
            valid = ~(np.isnan(df[feat]) | np.isnan(df[TARGET_COL]))
            x_s = np.sort(df[feat][valid])
            z = np.polyfit(df[feat][valid], df[TARGET_COL][valid], 2)
            ax.plot(x_s, np.poly1d(z)(x_s), "r--", linewidth=1.0, alpha=0.6)
        except Exception:
            pass

    for j in range(n, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle(f"Top {n} Features vs lgC (by |Spearman rho|)",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    print(f"[Fig2] Scatter matrix -> {output_path}")


# ============================================================
# Main
# ============================================================
def main():
    df, feature_cols = load_data(INPUT_FILE)

    print("\n" + "=" * 55)
    print("Spearman Correlation Summary (Feature vs lgC)")
    print("=" * 55)
    results = []
    for col in feature_cols:
        r, p = spearmanr(df[col], df[TARGET_COL])
        results.append({"Feature": col, "Spearman_r": round(r, 4), "p_value": p})
    summary = pd.DataFrame(results).sort_values("Spearman_r", key=abs, ascending=False)
    print(summary.to_string(index=False))

    plot_spearman_heatmap(df, feature_cols, OUTPUT_DIR / "spearman_heatmap.png")
    plot_scatter_matrix(df, feature_cols, OUTPUT_DIR / "scatter_matrix.png")

    print(f"\n{'=' * 55}")
    print("EDA complete -- observation only, no features removed.")
    print(f"Output: {OUTPUT_DIR}")
    print(f"{'=' * 55}")


if __name__ == "__main__":
    main()
