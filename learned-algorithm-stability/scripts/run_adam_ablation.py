#!/usr/bin/env python3
"""Compare weight-only perturbation vs. resetting Adam optimizer state (m_t, v_t)."""

from __future__ import annotations

import csv
from pathlib import Path

from tqdm import tqdm

from algostab.analysis import classify_algorithm, compute_algorithm_fingerprint
from algostab.data import create_fixed_splits
from algostab.forking import run_fork_branch
from algostab.models import build_model
from algostab.stability import compute_branch_vs_parent_stability, compute_functional_agreement
from algostab.training import load_checkpoint


def main() -> None:
    out_dir = Path("learned-algorithm-stability/outputs/ablations/adam_reset")
    out_csv = out_dir / "adam_reset_summary.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    parents = ["parent_002_seed22", "parent_003_seed33"]
    steps = [50, 500]
    alphas = [0.0, 0.01, 0.05]
    total_steps = 20000

    jobs = [(p, s, a) for p in parents for s in steps for a in alphas]
    pbar = tqdm(total=len(jobs), desc="Adam-reset ablation", unit="branch")

    rows = []
    for parent_id, fork_step, alpha in jobs:
        ckpt_dir = Path("learned-algorithm-stability/outputs/checkpoints") / parent_id
        p_ckpt = load_checkpoint(ckpt_dir / f"step_{total_steps:06d}.pt", map_location="cpu")
        meta = p_ckpt["dataset_meta"]
        split = create_fixed_splits(
            modulus=int(meta["modulus"]),
            train_fraction=float(meta["train_fraction"]),
            split_seed=int(meta["split_seed"]),
        )
        p_model = build_model(p_ckpt["config"], d_vocab=int(meta["vocab"]), n_ctx=int(meta["n_ctx"]))
        p_model.load_state_dict(p_ckpt["model_state_dict"])
        p_fp = compute_algorithm_fingerprint(p_model, modulus=int(meta["modulus"]))
        p_lbl = classify_algorithm(p_fp)

        alpha_tag = "ctrl" if alpha == 0.0 else f"a{alpha:.0e}".replace("-", "m")
        branch_id = f"{parent_id}_s{fork_step}_{alpha_tag}_reset"
        manifest = run_fork_branch(
            parent_id=parent_id,
            branch_id=branch_id,
            checkpoint_path=ckpt_dir / f"step_{fork_step:06d}.pt",
            split=split,
            alpha=alpha,
            perturbation_seed=1000,
            continuation_steps=total_steps - fork_step,
            output_dir=out_dir,
            accelerator="auto",
            eval_interval=2000,
            reset_optimizer=True,
        )
        b_ckpt = load_checkpoint(manifest["final_checkpoint_path"], map_location="cpu")
        b_model = build_model(b_ckpt["config"], d_vocab=int(meta["vocab"]), n_ctx=int(meta["n_ctx"]))
        b_model.load_state_dict(b_ckpt["model_state_dict"])
        b_fp = compute_algorithm_fingerprint(b_model, modulus=int(meta["modulus"]))
        b_lbl = classify_algorithm(b_fp)
        func = compute_functional_agreement(b_model, p_model, split.dataset.inputs)
        stab = compute_branch_vs_parent_stability(b_fp, p_fp, b_lbl, p_lbl)

        row = {
            "parent_id": parent_id,
            "fork_step": fork_step,
            "alpha": alpha,
            "reset_optimizer": True,
            "val_acc": manifest["final_metrics"]["val_acc"],
            "S_func": func["functional_agreement"],
            "D_alg": stab["algorithm_distance"],
            "parent_alg": p_lbl,
            "branch_alg": b_lbl,
            "branch_dist_irrel": b_fp["distance_irrelevance"],
            "branch_grad_sym": b_fp["gradient_symmetricity"],
        }
        rows.append(row)
        pbar.update(1)
        tqdm.write(
            f"[{branch_id}] val_acc={row['val_acc']:.4f} S_func={row['S_func']:.4f} "
            f"D_alg={row['D_alg']:.4f} ({p_lbl}->{b_lbl}, dist={row['branch_dist_irrel']:.3f}, grad={row['branch_grad_sym']:.3f})"
        )
    pbar.close()

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
