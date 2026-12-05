"""Check CSV hashes, values, Python syntax and Markdown links; no training."""

import argparse
import ast
from collections import Counter
import csv
import math
from pathlib import Path
import re
from urllib.parse import unquote

from export_datasets import ROOT, read_sheet, sha256


FEATURES = ["Imax", "trise", "tdecay", "tpeak", "RiseSlope", "DecaySlope", "FWHM", "AUC"]


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def same_number(a, b):
    return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-8)


def check_datasets(source_dir=None):
    manifest = read_csv(ROOT / "data/manifest.csv")
    assert len(manifest) == 4
    expected_dimensions = {
        "data/ECL_features_Pearson.csv": (408, 9),
        "data/ECL_features.csv": (400, 9),
        "data/ECL_feature_real.csv": (24, 9),
        "data/processed_data.csv": (408, 14),
    }
    assert {item["file"] for item in manifest} == set(expected_dimensions)
    for dataset in manifest:
        destination = ROOT / dataset["file"]
        assert sha256(destination) == dataset["sha256"], destination
        with destination.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.reader(stream))
        expected_rows, expected_columns = expected_dimensions[dataset["file"]]
        assert len(rows) - 1 == int(dataset["rows"]) == expected_rows, destination
        assert len(rows[0]) == int(dataset["columns"]) == expected_columns, destination
        assert all(len(row) == expected_columns for row in rows), destination
        expected_header = (["加标lgC"] + FEATURES if expected_rows == 24 else FEATURES + ["lgC"])
        if expected_columns == 14:
            expected_header += ["PeakSharpness", "Symmetry", "SlopeRatio", "AUC_normalized", "log_Imax"]
        assert rows[0] == expected_header, destination
        if source_dir is not None and dataset["source_excel"]:
            source = source_dir / dataset["source_excel"]
            assert sha256(source) == dataset["source_sha256"], source
            assert rows == read_sheet(source, dataset["source_sheet"]), destination
        assert all(value != "" and math.isfinite(float(value))
                   for row in rows[1:] for value in row), destination
        records = read_csv(destination)
        target = "加标lgC" if "加标lgC" in rows[0] else "lgC"
        counts = Counter(float(record[target]) for record in records)
        expected_levels = {-3.0, -2.0, -1.0, 0.3} if target == "加标lgC" else {
            -3.0, -2.0, -1.3, -1.0, -0.3, 0.0, 1.0, 1.6}
        assert set(counts) == expected_levels, destination
        expected_repeats = expected_rows // len(expected_levels)
        assert set(counts.values()) == {expected_repeats}, destination
        print(f"OK {dataset['file']}: {expected_rows} rows, schema, groups and SHA-256")

    original = read_csv(ROOT / "data/ECL_features_Pearson.csv")
    processed = read_csv(ROOT / "data/processed_data.csv")
    assert len(original) == len(processed) == 408
    for raw, row in zip(original, processed):
        assert all(same_number(raw[field], row[field]) for field in FEATURES + ["lgC"])
        expected = {
            "PeakSharpness": float(raw["Imax"]) / float(raw["FWHM"]),
            "Symmetry": float(raw["trise"]) / float(raw["tdecay"]),
            "SlopeRatio": float(raw["RiseSlope"]) / abs(float(raw["DecaySlope"])),
            "AUC_normalized": float(raw["AUC"]) / float(raw["Imax"]),
            "log_Imax": math.log(float(raw["Imax"])),
        }
        assert all(same_number(value, row[field]) for field, value in expected.items())
    print("OK existing processed_data.csv: 408 rows, original fields and five derived fields")

    standard = read_csv(ROOT / "data/ECL_features.csv")
    differences = []
    for row in standard:
        matching = [raw for raw in original
                    if all(same_number(raw[field], row[field]) for field in FEATURES)]
        assert matching, f"No matching feature vector for Imax={row['Imax']}"
        if not any(same_number(raw["lgC"], row["lgC"]) for raw in matching):
            differences.append((float(row["Imax"]), float(matching[0]["lgC"]), float(row["lgC"])))
    expected_differences = [
        (1064.0, -1.0, -2.0), (3698.0, -0.3, 0.0), (4616.0, 1.6, 1.0),
        (4634.0, 1.6, 1.0), (4713.0, 1.0, 1.6), (4729.0, 1.0, 1.6),
    ]
    assert sorted(differences) == sorted(expected_differences), differences
    print("OK documented six label differences; source labels are preserved")


def check_code_and_links():
    scripts = sorted(list(ROOT.glob("*.py")) + list((ROOT / "tools").glob("*.py")))
    for path in scripts:
        ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    print(f"OK Python syntax: {len(scripts)} files (no imports of training modules)")

    documents = [ROOT / "README.md"]
    for directory in ["docs", "reports"]:
        documents.extend((ROOT / directory).rglob("*.md"))
    links = 0
    for path in documents:
        text = re.sub(r"```.*?```", "", path.read_text(encoding="utf-8"), flags=re.S)
        for match in re.finditer(r"!?\[[^\]]*\]\(([^)]+)\)", text):
            target = match.group(1).strip().strip("<>")
            if re.match(r"[A-Za-z][A-Za-z0-9+.-]*:", target) or target.startswith("#"):
                continue
            target = unquote(target.split("#", 1)[0])
            assert (path.parent / target).exists(), f"Broken link in {path}: {target}"
            links += 1
    print(f"OK {len(documents)} Markdown files: {links} local links resolve")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, help="Optionally compare with local original Excel files")
    args = parser.parse_args()
    check_datasets(args.source_dir)
    check_code_and_links()
    print("Project verification passed. No model was trained and no plot regenerated.")


if __name__ == "__main__":
    main()
