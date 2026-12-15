"""Lightweight JSONL and CSV experiment logging."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Mapping


class ExperimentLogger:
    """Append-only JSONL and CSV logger for metrics and experiment manifests."""

    def __init__(self, log_dir: str | Path, run_id: str) -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id
        self.jsonl_path = self.log_dir / f"{run_id}_metrics.jsonl"
        self.csv_path = self.log_dir / f"{run_id}_metrics.csv"
        self._csv_fieldnames: list[str] | None = None

    def log_metrics(self, record: Mapping[str, Any]) -> None:
        """Append one metric record to both JSONL and CSV files."""
        row = {"run_id": self.run_id, **record}
        with self.jsonl_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, default=str) + "\n")

        write_header = not self.csv_path.exists()
        if self._csv_fieldnames is None:
            self._csv_fieldnames = list(row.keys())
        with self.csv_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self._csv_fieldnames, extrasaction="ignore")
            if write_header:
                writer.writeheader()
            writer.writerow(row)

    @staticmethod
    def write_manifest(path: str | Path, manifest: Mapping[str, Any]) -> Path:
        """Write a JSON manifest file atomically."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, sort_keys=True, default=str)
        return out_path
