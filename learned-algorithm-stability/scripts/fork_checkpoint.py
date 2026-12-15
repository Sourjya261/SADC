#!/usr/bin/env python3
"""Fork a single parent checkpoint with a controlled weight perturbation."""

from __future__ import annotations

import argparse
from pathlib import Path

from algostab.data import create_fixed_splits
from algostab.forking import run_fork_branch
from algostab.training import load_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description="Fork a checkpoint and continue training.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Parent checkpoint .pt path.")
    parser.add_argument("--parent-id", type=str, required=True)
    parser.add_argument("--branch-id", type=str, required=True)
    parser.add_argument("--alpha", type=float, required=True, help="Relative L2 perturbation scale.")
    parser.add_argument("--perturbation-seed", type=int, required=True)
    parser.add_argument("--continuation-steps", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--accelerator", type=str, default="auto")
    args = parser.parse_args()

    ckpt = load_checkpoint(args.checkpoint, map_location="cpu")
    meta = ckpt["dataset_meta"]
    split = create_fixed_splits(
        modulus=int(meta["modulus"]),
        train_fraction=float(meta["train_fraction"]),
        split_seed=int(meta["split_seed"]),
        diff_vocab=bool(meta["diff_vocab"]),
        eqn_sign=bool(meta["eqn_sign"]),
    )

    manifest = run_fork_branch(
        parent_id=args.parent_id,
        branch_id=args.branch_id,
        checkpoint_path=args.checkpoint,
        split=split,
        alpha=args.alpha,
        perturbation_seed=args.perturbation_seed,
        continuation_steps=args.continuation_steps,
        output_dir=args.output_dir,
        accelerator=args.accelerator,
    )
    print(f"[{args.branch_id}] done: final_metrics={manifest['final_metrics']}")


if __name__ == "__main__":
    main()
