#!/usr/bin/env python3
"""Run a perturbation sweep across parent checkpoints and evaluate stability."""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

from tqdm import tqdm

from algostab.analysis import classify_algorithm, compute_algorithm_fingerprint
from algostab.data import create_fixed_splits
from algostab.forking import run_fork_branch
from algostab.models import build_model
from algostab.stability import (
    compute_branch_vs_parent_stability,
    compute_functional_agreement,
    compute_performance_agreement,
)
from algostab.training import load_checkpoint


def load_model_from_ckpt(ckpt_path: Path):
    ckpt = load_checkpoint(ckpt_path, map_location="cpu")
    cfg = ckpt["config"]
    meta = ckpt["dataset_meta"]
    model = build_model(cfg, d_vocab=int(meta["vocab"]), n_ctx=int(meta["n_ctx"]))
    model.load_state_dict(ckpt["model_state_dict"])
    return model, ckpt


def main() -> None:
    parser = argparse.ArgumentParser(description="Run controlled weight-perturbation sweep.")
    parser.add_argument("--parents", type=str, nargs="+", required=True)
    parser.add_argument("--steps", type=int, nargs="+", required=True)
    parser.add_argument("--alphas", type=float, nargs="+", required=True)
    parser.add_argument("--directions", type=int, default=4)
    parser.add_argument("--total-steps", type=int, default=20000)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--summary-csv", type=Path, default=Path("outputs/summaries/sweep_summary.csv"))
    parser.add_argument("--accelerator", type=str, default="auto")
    args = parser.parse_args()

    args.summary_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "parent_id",
        "fork_step",
        "alpha",
        "direction",
        "branch_id",
        "val_acc",
        "val_loss",
        "delta_val_acc",
        "delta_val_loss",
        "functional_agreement",
        "mean_logit_l2",
        "parent_algorithm",
        "branch_algorithm",
        "algorithm_class_match",
        "algorithm_distance",
        "delta_dist_irrel",
        "delta_grad_sym",
        "delta_circularity",
        "branch_dist_irrel",
        "branch_grad_sym",
        "branch_circularity",
        "actual_relative_norm",
        "elapsed_s",
    ]

    write_header = not args.summary_csv.exists()
    csv_file = args.summary_csv.open("a", newline="", encoding="utf-8")
    writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
    if write_header:
        writer.writeheader()

    total_branches = (
        len(args.parents)
        * len(args.steps)
        * sum(1 if a == 0.0 else args.directions for a in args.alphas)
    )
    pbar = tqdm(total=total_branches, desc="Perturbation sweep", unit="branch", dynamic_ncols=True)

    try:
        for parent_id in args.parents:
            parent_ckpt_dir = args.output_dir / "checkpoints" / parent_id
            parent_final_path = parent_ckpt_dir / f"step_{args.total_steps:06d}.pt"
            parent_model, parent_ckpt = load_model_from_ckpt(parent_final_path)
            meta = parent_ckpt["dataset_meta"]
            split = create_fixed_splits(
                modulus=int(meta["modulus"]),
                train_fraction=float(meta["train_fraction"]),
                split_seed=int(meta["split_seed"]),
                diff_vocab=bool(meta["diff_vocab"]),
                eqn_sign=bool(meta["eqn_sign"]),
            )
            modulus = int(meta["modulus"])
            diff_vocab = bool(meta["diff_vocab"])
            eqn_sign = bool(meta["eqn_sign"])

            parent_fp = compute_algorithm_fingerprint(
                parent_model, modulus=modulus, diff_vocab=diff_vocab, eqn_sign=eqn_sign
            )
            parent_label = classify_algorithm(parent_fp)
            parent_metrics = parent_ckpt["metrics"]

            for fork_step in args.steps:
                ckpt_path = parent_ckpt_dir / f"step_{fork_step:06d}.pt"
                cont_steps = args.total_steps - fork_step

                for alpha in args.alphas:
                    n_dirs = 1 if alpha == 0.0 else args.directions
                    for d_idx in range(n_dirs):
                        t0 = time.time()
                        pert_seed = 1000 + d_idx
                        alpha_tag = "ctrl" if alpha == 0.0 else f"a{alpha:.0e}".replace("-", "m").replace("+", "p")
                        branch_id = f"{parent_id}_s{fork_step}_{alpha_tag}_d{d_idx}"

                        manifest = run_fork_branch(
                            parent_id=parent_id,
                            branch_id=branch_id,
                            checkpoint_path=ckpt_path,
                            split=split,
                            alpha=alpha,
                            perturbation_seed=pert_seed,
                            continuation_steps=cont_steps,
                            output_dir=args.output_dir / "forks",
                            accelerator=args.accelerator,
                            eval_interval=1000,
                        )

                        branch_model, branch_ckpt = load_model_from_ckpt(Path(manifest["final_checkpoint_path"]))
                        branch_fp = compute_algorithm_fingerprint(
                            branch_model, modulus=modulus, diff_vocab=diff_vocab, eqn_sign=eqn_sign
                        )
                        branch_label = classify_algorithm(branch_fp)
                        func_stab = compute_functional_agreement(
                            branch_model, parent_model, split.dataset.inputs
                        )
                        perf_stab = compute_performance_agreement(
                            manifest["final_metrics"], parent_metrics
                        )
                        alg_stab = compute_branch_vs_parent_stability(
                            branch_fp, parent_fp, branch_label, parent_label
                        )

                        row = {
                            "parent_id": parent_id,
                            "fork_step": fork_step,
                            "alpha": alpha,
                            "direction": d_idx,
                            "branch_id": branch_id,
                            "val_acc": manifest["final_metrics"]["val_acc"],
                            "val_loss": manifest["final_metrics"]["val_loss"],
                            **perf_stab,
                            **func_stab,
                            "parent_algorithm": parent_label,
                            "branch_algorithm": branch_label,
                            **alg_stab,
                            "branch_dist_irrel": branch_fp["distance_irrelevance"],
                            "branch_grad_sym": branch_fp["gradient_symmetricity"],
                            "branch_circularity": branch_fp["circularity"],
                            "actual_relative_norm": manifest["perturbation"]["actual_relative_norm"],
                            "elapsed_s": round(time.time() - t0, 2),
                        }
                        writer.writerow(row)
                        csv_file.flush()
                        pbar.update(1)
                        pbar.set_postfix(
                            branch=branch_id,
                            D_alg=f"{row['algorithm_distance']:.4f}",
                            S_func=f"{row['functional_agreement']:.3f}",
                        )
                        tqdm.write(
                            f"[{branch_id}] {row['elapsed_s']}s | "
                            f"val_acc={row['val_acc']:.4f} S_func={row['functional_agreement']:.4f} "
                            f"D_alg={row['algorithm_distance']:.4f} "
                            f"({parent_label}->{branch_label}, dist={row['branch_dist_irrel']:.3f}, grad={row['branch_grad_sym']:.3f})"
                        )
    finally:
        pbar.close()
        csv_file.close()


if __name__ == "__main__":
    main()
