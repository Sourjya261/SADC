#!/usr/bin/env python3
"""Evaluate Clock/Pizza & Fourier fingerprints across saved checkpoints."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from algostab.analysis import classify_algorithm, compute_algorithm_fingerprint
from algostab.models import build_model
from algostab.training import load_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate checkpoints in a directory.")
    parser.add_argument("--checkpoint-dir", type=Path, required=True, help="Directory of .pt checkpoints.")
    parser.add_argument("--out-csv", type=Path, default=None, help="Optional CSV output path.")
    args = parser.parse_args()

    ckpts = sorted(args.checkpoint_dir.glob("*.pt"))
    rows = []
    for ckpt_path in ckpts:
        ckpt = load_checkpoint(ckpt_path, map_location="cpu")
        cfg = ckpt["config"]
        meta = ckpt["dataset_meta"]
        model = build_model(cfg, d_vocab=int(meta["vocab"]), n_ctx=int(meta["n_ctx"]))
        model.load_state_dict(ckpt["model_state_dict"])
        fp = compute_algorithm_fingerprint(
            model,
            modulus=int(meta["modulus"]),
            diff_vocab=bool(meta.get("diff_vocab", False)),
            eqn_sign=bool(meta.get("eqn_sign", False)),
        )
        label = classify_algorithm(fp)
        metrics = ckpt.get("metrics", {})
        row = {
            "checkpoint": ckpt_path.name,
            "step": ckpt["global_step"],
            "val_acc": metrics.get("val_acc"),
            "val_loss": metrics.get("val_loss"),
            "algorithm": label,
            **fp,
        }
        rows.append(row)
        print(
            f"step={row['step']:6d} | val_acc={row['val_acc']} | "
            f"alg={label:5s} | dist_irrel={row['distance_irrelevance']:.3f} "
            f"grad_sym={row['gradient_symmetricity']:.3f} circ={row['circularity']:.3f}"
        )

    if args.out_csv and rows:
        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.out_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
