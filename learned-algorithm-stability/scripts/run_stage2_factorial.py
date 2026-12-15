#!/usr/bin/env python3
"""Stage 2: 2x2 Weight vs. Adam-Moments Factorial under Fixed Horizon (K=5000)."""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import subspace_angles
from tqdm import tqdm

from algostab.analysis.clock_metrics import (
    compute_circularity,
    compute_distance_irrelevance,
    compute_gradient_symmetricity,
)
from algostab.data import create_fixed_splits
from algostab.forking.perturbations import apply_weight_perturbation
from algostab.forking.state_restore import restore_training_state
from algostab.models import build_model
from algostab.stability.functional_stability import compute_functional_agreement
from algostab.training.metrics import evaluate_loss_and_accuracy
from algostab.training.optimizer import cross_entropy_high_precision
from algostab.utils.hashing import hash_state_dict
from algostab.utils.reproducibility import resolve_device


def reset_adam_moments_only(optimizer: torch.optim.Optimizer) -> None:
    """Zero Adam exp_avg (m_t) and exp_avg_sq (v_t) while preserving step counters."""
    for state in optimizer.state.values():
        if "exp_avg" in state and isinstance(state["exp_avg"], torch.Tensor):
            state["exp_avg"].zero_()
        if "exp_avg_sq" in state and isinstance(state["exp_avg_sq"], torch.Tensor):
            state["exp_avg_sq"].zero_()
        if "max_exp_avg_sq" in state and isinstance(state["max_exp_avg_sq"], torch.Tensor):
            state["max_exp_avg_sq"].zero_()


def topk_subspace_dist(model_a: torch.nn.Module, model_b: torch.nn.Module, modulus: int, k: int = 8) -> float:
    def _basis(m: torch.nn.Module) -> np.ndarray:
        we = m.embed.W_E.detach().cpu().numpy().T[:modulus]
        we_c = we - we.mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(we_c, full_matrices=False)
        return vt[:k].T

    ang = subspace_angles(_basis(model_a), _basis(model_b))
    return float(1.0 - np.mean(np.cos(ang)))


def run_cell_branch(
    ckpt_path: Path,
    split,
    condition: str,
    alpha: float,
    pert_seed: int,
    horizon: int,
    device: torch.device,
    ctrl_end_model: torch.nn.Module | None,
    ctrl_end_metrics: dict[str, float] | None,
):
    restored = restore_training_state(ckpt_path, device=device)
    model = restored["model"]
    optimizer = restored["optimizer"]
    scheduler = restored["scheduler"]
    meta = restored["dataset_meta"]
    modulus = int(meta["modulus"])

    x_train = split.x_train.to(device)
    y_train = split.y_train.to(device)
    x_test = split.x_test.to(device)
    y_test = split.y_test.to(device)

    unpert_model = build_model(restored["config"], d_vocab=int(meta["vocab"]), n_ctx=int(meta["n_ctx"])).cpu()
    unpert_model.load_state_dict(restored["checkpoint"]["model_state_dict"])
    pre_loss, _ = evaluate_loss_and_accuracy(unpert_model, split.x_test, split.y_test)

    if alpha > 0.0:
        apply_weight_perturbation(model, alpha=alpha, perturbation_seed=pert_seed, mode="tensor_wise")
    if condition in ("adam_reset", "joint"):
        reset_adam_moments_only(optimizer)

    t0_model_hash = hash_state_dict(model.state_dict())

    # Immediate t+0 measurements
    t0_loss, t0_acc = evaluate_loss_and_accuracy(model, x_test, y_test)
    t0_func = compute_functional_agreement(model, unpert_model, split.dataset.inputs)
    t0_sub = topk_subspace_dist(model, unpert_model, modulus=modulus)
    t0_di = compute_distance_irrelevance(model, modulus=modulus)
    t0_gs = compute_gradient_symmetricity(model, modulus=modulus)
    t0_circ = compute_circularity(model, modulus=modulus)

    for _ in range(horizon):
        model.train()
        out = model(x_train)[:, -1, :]
        loss = cross_entropy_high_precision(out, y_train)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

    end_loss, end_acc = evaluate_loss_and_accuracy(model, x_test, y_test)
    end_di = compute_distance_irrelevance(model, modulus=modulus)
    end_gs = compute_gradient_symmetricity(model, modulus=modulus)
    end_circ = compute_circularity(model, modulus=modulus)

    if condition == "control":
        ctrl_end_model = model.cpu()
        ctrl_end_metrics = {
            "val_loss": end_loss,
            "val_acc": end_acc,
            "dist_irrel": end_di,
            "grad_sym": end_gs,
            "circularity": end_circ,
        }

    end_func = compute_functional_agreement(model, ctrl_end_model, split.dataset.inputs)
    end_sub = topk_subspace_dist(model, ctrl_end_model, modulus=modulus)

    row = {
        "condition": condition,
        "alpha": alpha,
        "pert_seed": pert_seed,
        "t0_model_hash": t0_model_hash,
        "t0_val_acc": t0_acc,
        "t0_val_loss": t0_loss,
        "t0_delta_val_loss": abs(t0_loss - pre_loss),
        "t0_logit_l2": t0_func["mean_logit_l2"],
        "t0_S_func": t0_func["functional_agreement"],
        "t0_subspace_dist": t0_sub,
        "t0_dist_irrel": t0_di,
        "t0_grad_sym": t0_gs,
        "t0_circularity": t0_circ,
        "end_val_acc": end_acc,
        "end_val_loss": end_loss,
        "end_delta_val_loss": abs(end_loss - ctrl_end_metrics["val_loss"]),
        "end_logit_l2": end_func["mean_logit_l2"],
        "end_S_func": end_func["functional_agreement"],
        "end_subspace_dist": end_sub,
        "end_dist_irrel": end_di,
        "end_grad_sym": end_gs,
        "end_circularity": end_circ,
        "end_delta_dist_irrel": abs(end_di - ctrl_end_metrics["dist_irrel"]),
        "end_delta_grad_sym": abs(end_gs - ctrl_end_metrics["grad_sym"]),
        "end_delta_circularity": abs(end_circ - ctrl_end_metrics["circularity"]),
    }
    return ctrl_end_model, ctrl_end_metrics, row


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2: 2x2 Weight vs Adam-Moments Factorial.")
    parser.add_argument("--parents", type=str, nargs="+", required=True)
    parser.add_argument("--ckpt-root", type=Path, required=True)
    parser.add_argument("--steps", type=int, nargs="+", default=[50, 150, 500, 5000])
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.05, 0.1])
    parser.add_argument("--directions", type=int, default=3)
    parser.add_argument("--horizon", type=int, default=5000)
    parser.add_argument("--summary-csv", type=Path, required=True)
    parser.add_argument("--accelerator", type=str, default="auto")
    args = parser.parse_args()

    device = resolve_device(args.accelerator)
    args.summary_csv.parent.mkdir(parents=True, exist_ok=True)
    per_cell = 2 + 2 * len(args.alphas) * args.directions
    total = len(args.parents) * len(args.steps) * per_cell
    pbar = tqdm(total=total, desc=f"Stage2 Factorial K={args.horizon}", unit="branch", dynamic_ncols=True)

    writer = None
    f = args.summary_csv.open("w", newline="", encoding="utf-8")
    try:
        for parent_id in args.parents:
            for fork_step in args.steps:
                ckpt_path = args.ckpt_root / parent_id / f"step_{fork_step:06d}.pt"
                ckpt = restore_training_state(ckpt_path, device="cpu")["checkpoint"]
                meta = ckpt["dataset_meta"]
                split = create_fixed_splits(
                    modulus=int(meta["modulus"]),
                    train_fraction=float(meta["train_fraction"]),
                    split_seed=int(meta["split_seed"]),
                )

                # 1. Control (alpha=0, Adam preserved)
                t0 = time.time()
                ctrl_m, ctrl_met, row_ctrl = run_cell_branch(
                    ckpt_path, split, "control", 0.0, 0, args.horizon, device, None, None
                )
                for cond_row, elapsed in [(row_ctrl, time.time() - t0)]:
                    out_row = {"parent_id": parent_id, "fork_step": fork_step, "horizon": args.horizon, **cond_row, "elapsed_s": round(elapsed, 2)}
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=list(out_row.keys()))
                        writer.writeheader()
                    writer.writerow(out_row)
                    f.flush()
                    pbar.update(1)

                # 2. Adam-reset-only (alpha=0, Adam moments reset)
                t0 = time.time()
                _, _, row_rst = run_cell_branch(
                    ckpt_path, split, "adam_reset", 0.0, 0, args.horizon, device, ctrl_m, ctrl_met
                )
                out_row = {"parent_id": parent_id, "fork_step": fork_step, "horizon": args.horizon, **row_rst, "elapsed_s": round(time.time() - t0, 2)}
                writer.writerow(out_row)
                f.flush()
                pbar.update(1)

                # 3 & 4. Paired Weight-only and Joint conditions
                for alpha in args.alphas:
                    for d_idx in range(args.directions):
                        p_seed = 1000 + d_idx
                        for cond in ("weight_only", "joint"):
                            t0 = time.time()
                            _, _, r = run_cell_branch(
                                ckpt_path, split, cond, alpha, p_seed, args.horizon, device, ctrl_m, ctrl_met
                            )
                            out_row = {"parent_id": parent_id, "fork_step": fork_step, "horizon": args.horizon, **r, "elapsed_s": round(time.time() - t0, 2)}
                            writer.writerow(out_row)
                            f.flush()
                            pbar.update(1)
                            pbar.set_postfix(step=fork_step, cond=cond, sub=f"{r['end_subspace_dist']:.4f}")
    finally:
        pbar.close()
        f.close()


if __name__ == "__main__":
    main()
