"""Write data/<name>.csv (first column label 0/1, then the features) from the files of the UCI Machine Learning Repository.

Usage: python prepare_data.py <folder with wdbc.data, diabetes_data_upload.csv and "Indian Liver Patient Dataset (ILPD).csv">
wdbc      Breast Cancer Wisconsin (Diagnostic): 569 samples, 30 features, positive class malignant
diabetes  Early Stage Diabetes Risk Prediction: 520 samples, 16 features, positive class Positive
ilpd      Indian Liver Patient Dataset: samples with a missing value are removed, 10 features, positive class liver patient
"""
from __future__ import annotations

import csv
import pathlib
import sys

OUT = pathlib.Path(__file__).parent / "data"
WORDS = {"yes": 1.0, "no": 0.0, "male": 1.0, "female": 0.0, "positive": 1.0, "negative": 0.0}


def number(v: str) -> float:
    return WORDS[v.strip().lower()] if v.strip().lower() in WORDS else float(v)


def write(name: str, rows: list[list[float]]) -> None:
    with open(OUT / f"{name}.csv", "w", newline="") as fh:
        csv.writer(fh, lineterminator="\n").writerows([[repr(v) if v != int(v) else str(int(v)) for v in r] for r in rows])
    print(name, len(rows), "samples", len(rows[0]) - 1, "features", int(sum(r[0] for r in rows)), "positive")


def main(src: pathlib.Path) -> None:
    rows = [r for r in csv.reader(open(src / "wdbc.data")) if r]
    write("wdbc", [[1.0 if r[1] == "M" else 0.0] + [float(v) for v in r[2:]] for r in rows])
    rows = [r for r in csv.reader(open(src / "diabetes_data_upload.csv")) if r][1:]
    write("diabetes", [[number(r[-1])] + [number(v) for v in r[:-1]] for r in rows])
    rows = [r for r in csv.reader(open(src / "Indian Liver Patient Dataset (ILPD).csv")) if r]
    full = [r for r in rows if all(v.strip() for v in r)]
    write("ilpd", [[1.0 if float(r[-1]) == 1 else 0.0] + [number(v) for v in r[:-1]] for r in full])


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]))
