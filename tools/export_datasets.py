"""Export the three original Excel sheets to CSV using Python's standard library.

No model is imported or executed. Numeric text is copied from Excel's stored
cell values, preserving row order and labels. Only the requested sheet is read.
"""

import argparse
import csv
import hashlib
from pathlib import Path
import posixpath
import re
from xml.etree import ElementTree as ET
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
NS = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
DATASETS = [
    ("ECL_features_Pearson.xlsx", "Features", "ECL_features_Pearson.csv", 408),
    ("ECL_features.xlsx", "Features", "ECL_features.csv", 400),
    ("ECL feature-real.xlsx", "Sheet1", "ECL_feature_real.csv", 24),
]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_sheet(path, sheet_name):
    with ZipFile(path) as archive:
        workbook = ET.fromstring(archive.read("xl/workbook.xml"))
        sheet = next(s for s in workbook.findall("s:sheets/s:sheet", NS)
                     if s.attrib["name"] == sheet_name)
        rel_id = sheet.attrib[f"{{{REL_NS}}}id"]
        relations = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        target = next(r.attrib["Target"] for r in relations if r.attrib["Id"] == rel_id)
        part = (target.lstrip("/") if target.startswith("/")
                else posixpath.normpath(posixpath.join("xl", target)))
        strings = []
        if "xl/sharedStrings.xml" in archive.namelist():
            shared = ET.fromstring(archive.read("xl/sharedStrings.xml"))
            strings = ["".join(s.itertext()) for s in shared]
        xml = ET.fromstring(archive.read(part))
        rows = []
        for row in xml.findall("s:sheetData/s:row", NS):
            cells = {}
            for cell in row.findall("s:c", NS):
                column = re.match(r"[A-Z]+", cell.attrib["r"]).group()
                index = 0
                for char in column:
                    index = index * 26 + ord(char) - ord("A") + 1
                value = cell.findtext("s:v", default="", namespaces=NS)
                if cell.attrib.get("t") == "s":
                    value = strings[int(value)]
                elif cell.attrib.get("t") == "inlineStr":
                    value = "".join(cell.find("s:is", NS).itertext())
                if cell.find("s:f", NS) is not None and value == "":
                    raise ValueError(f"Formula has no cached value: {cell.attrib['r']}")
                cells[index - 1] = value
            if cells:
                rows.append([cells.get(i, "") for i in range(max(cells) + 1)])
        return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True,
                        help="Local directory containing the three original Excel files")
    args = parser.parse_args()
    manifest = []
    for source_name, sheet, csv_name, expected_count in DATASETS:
        source = args.source_dir / source_name
        destination = ROOT / "data" / csv_name
        rows = read_sheet(source, sheet)
        if len(rows) - 1 != expected_count:
            raise ValueError(f"Unexpected row count in {source_name}: {len(rows) - 1}")
        with destination.open("w", encoding="utf-8", newline="") as stream:
            csv.writer(stream, lineterminator="\n").writerows(rows)
        manifest.append({
            "file": destination.relative_to(ROOT).as_posix(),
            "rows": expected_count, "columns": len(rows[0]), "sha256": sha256(destination),
            "source_excel": source_name, "source_sheet": sheet, "source_sha256": sha256(source),
        })
        print(f"{source_name} [{sheet}] -> data/{csv_name}: {len(rows) - 1} rows")
    processed = ROOT / "data" / "processed_data.csv"
    if processed.exists():
        with processed.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.reader(stream))
        manifest.append({
            "file": "data/processed_data.csv", "rows": len(rows) - 1,
            "columns": len(rows[0]), "sha256": sha256(processed),
            "source_excel": "", "source_sheet": "", "source_sha256": "",
        })
    with (ROOT / "data" / "manifest.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(manifest[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(manifest)


if __name__ == "__main__":
    main()
