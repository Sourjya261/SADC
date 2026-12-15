#!/usr/bin/env python3
"""Aggregate per-parent sweep CSVs and compute parent-clustered summary statistics."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from algostab.stability.statistical_analysis import summarize_by_step_and_alpha


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate pilot/confirmatory sweep CSVs.")
    parser.add_argument("--csvs", type=Path, nargs="+", required=True)
    parser.add_argument("--out-csv", type=Path, default=Path("outputs/summaries/aggregated_summary.csv"))
    args = parser.parse_args()

    frames = [pd.read_csv(p) for p in args.csvs if p.exists()]
    if not frames:
        raise FileNotFoundError("No input CSV files found.")
    df = pd.concat(frames, ignore_index=True)

    summary = summarize_by_step_and_alpha(df)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.out_csv, index=False)

    print(f"Total branches: {len(df)} across {df['parent_id'].nunique()} parents")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
