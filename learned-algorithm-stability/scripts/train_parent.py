#!/usr/bin/env python3
"""Train one or more independent parent models from a YAML config."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from algostab.data import create_fixed_splits
from algostab.training import train_parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Train parent models for modular addition.")
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML config.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"), help="Base output directory.")
    parser.add_argument("--seeds", type=int, nargs="*", default=None, help="Override parent seeds.")
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    split = create_fixed_splits(
        modulus=int(cfg["modulus"]),
        train_fraction=float(cfg.get("train_fraction", 0.8)),
        split_seed=int(cfg.get("split_seed", 0)),
        diff_vocab=bool(cfg.get("diff_vocab", False)),
        eqn_sign=bool(cfg.get("eqn_sign", False)),
    )

    seeds = args.seeds if args.seeds else cfg.get("parent_seeds", [11])
    for idx, seed in enumerate(seeds, start=1):
        run_id = f"parent_{idx:03d}_seed{seed}"
        res = train_parent(
            config=cfg,
            split=split,
            seed=int(seed),
            run_id=run_id,
            checkpoint_dir=args.output_dir / "checkpoints" / run_id,
            log_dir=args.output_dir / "metrics",
            checkpoint_steps=[int(s) for s in cfg.get("checkpoint_steps", [])] or None,
            checkpoint_interval=int(cfg.get("checkpoint_interval", 1000)),
            eval_interval=int(cfg.get("eval_interval", 500)),
        )
        print(f"[{run_id}] finished: {res['final_metrics']}")


if __name__ == "__main__":
    main()
