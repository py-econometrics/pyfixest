"""Print a Markdown comparison of two `bench.py` result files."""

from __future__ import annotations

import sys

import pandas as pd


def main(baseline_path: str, candidate_path: str) -> None:
    """Print one row per case with both engines and their ratio."""
    baseline, candidate = pd.read_csv(baseline_path), pd.read_csv(candidate_path)
    names = (baseline["label"].iloc[0], candidate["label"].iloc[0])
    merged = baseline.merge(candidate, on=["case", "n", "models"], suffixes=names)
    columns = ["matrix_min_s", "fit_min_s", "peak_rss_gb"]
    header = ["case", "n", "models"]
    for column in columns:
        short = column.replace("_min_s", " (s)").replace("peak_rss_gb", "peak RSS (GB)")
        header += [f"{short} {names[0]}", f"{short} {names[1]}", "ratio"]
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for _, row in merged.iterrows():
        cells = [row["case"], f"{row['n']:,}", str(row["models"])]
        for column in columns:
            old, new = row[column + names[0]], row[column + names[1]]
            cells += [f"{old:.2f}", f"{new:.2f}", f"{new / old:.2f}x"]
        print("| " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
