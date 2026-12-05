"""
ECL-ML-Multifeature --- Data Preprocessing (v2)
================================================
Loads data/ECL_features_Pearson.csv, validates integrity,
engineers 5 derived features, outputs processed_data.csv.
"""

import numpy as np
import pandas as pd
from pathlib import Path

# ============================================================
# Config
# ============================================================
DATA_DIR = Path(__file__).resolve().parent
INPUT_FILE = DATA_DIR / "data" / "ECL_features_Pearson.csv"
OUTPUT_FILE = DATA_DIR / "data" / "processed_data.csv"

ORIGINAL_FEATS = ["Imax", "trise", "tdecay", "tpeak",
                  "RiseSlope", "DecaySlope", "FWHM", "AUC"]
TARGET_COL = "lgC"
RANDOM_SEED = 42


# ============================================================
# Feature Engineering
# ============================================================
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive 5 physically-meaningful features from the 8 originals."""
    df = df.copy()

    df["PeakSharpness"]  = df["Imax"] / df["FWHM"]
    df["Symmetry"]       = df["trise"] / df["tdecay"]
    df["SlopeRatio"]     = df["RiseSlope"] / np.abs(df["DecaySlope"])
    df["AUC_normalized"] = df["AUC"] / df["Imax"]
    df["log_Imax"]       = np.log(df["Imax"])

    print("\n[FEATURE ENG] 5 derived features added:")
    for f in ["PeakSharpness", "Symmetry", "SlopeRatio",
              "AUC_normalized", "log_Imax"]:
        print(f"  {f:>18s}: [{df[f].min():.4f}, {df[f].max():.4f}]")

    return df


# ============================================================
# Data Loading & Validation
# ============================================================
def load_data(filepath: Path) -> pd.DataFrame:
    df = pd.read_csv(filepath)
    print(f"[LOAD] {filepath.name}: {df.shape[0]} rows x {df.shape[1]} cols")
    return df


def validate_data(df: pd.DataFrame, feature_cols: list) -> None:
    print("\n" + "=" * 55)
    print("Data Validation")
    print("=" * 55)

    missing = df[feature_cols + [TARGET_COL]].isnull().sum()
    missing = missing[missing > 0]
    print(f"[{'OK' if len(missing)==0 else 'WARN'}] missing: {len(missing)}")

    dup = df.duplicated().sum()
    print(f"[{'OK' if dup==0 else 'WARN'}] duplicates: {dup}")

    print(f"\n[TARGET] lgC levels: {sorted(df[TARGET_COL].unique())}")
    for lg in sorted(df[TARGET_COL].unique()):
        print(f"  lgC={lg:>5.1f} -> {(df[TARGET_COL]==lg).sum()} samples")

    print(f"\n[FEATURES] {len(feature_cols)} total:")
    for col in feature_cols:
        print(f"  {col:>18s}: [{df[col].min():10.4f}, {df[col].max():10.4f}]"
              f"  mean={df[col].mean():9.2f}  std={df[col].std():9.2f}")


def save_processed_data(df: pd.DataFrame, output_path: Path) -> None:
    df.to_csv(output_path, index=False)
    print(f"\n[SAVE] -> {output_path}")


# ============================================================
# Main
# ============================================================
def main():
    np.random.seed(RANDOM_SEED)

    df = load_data(INPUT_FILE)
    df = engineer_features(df)

    all_features = ORIGINAL_FEATS + [
        "PeakSharpness", "Symmetry", "SlopeRatio",
        "AUC_normalized", "log_Imax"
    ]

    validate_data(df, all_features)
    save_processed_data(df, OUTPUT_FILE)

    print(f"\n{'=' * 55}")
    print(f"Done: {df.shape[0]} samples, {len(all_features)} features, 1 target")
    print(f"{'=' * 55}")


if __name__ == "__main__":
    main()
