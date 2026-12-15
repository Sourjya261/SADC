#!/usr/bin/env python3
"""Fixed-horizon checkpoint forking (K updates) with immediate t+0 diagnostics."""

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
    compute_distance_irrelevance,
    compute_gradient_symmetricity,
)
from algostab.analysis.fourier_analysis import embedding_power_spectrum, key_frequencies, jaccard
from algostab.data import create_fixed_splits
from algostab.forking.perturbations import apply_weight_perturbation
from algostab.forking.state_restore import restore_training_state
from algostab.models import build_model
from algostab.stability.functional_stability import compute_functional_agreement
from algostab.training.metrics import evaluate_loss_and_accuracy
from algostab.training.optimizer import cross_entropy_high_precision
from algostab.utils.reproducibility import resolve_device


def topk_subspace_dist(model_a: torch.nn.Module, model_b: torch.nn.Module, modulus: int, k: int = 8) -> float:
    def _basis(m: torch.nn.Module) -> np.ndarray:
        we = m.embed.W_E.detach().cpu().numpy().T[:modulus]
        we_c = we - we.mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(we_c, full_matrices=False)
        return vt[:k].T

    ang = subspace_angles(_basis(model_a), _basis(model_b))
    return float(1.0 - np.mean(np.cos(ang)))


def group_rel_norms(per_param: dict[str, dict[str, float]]) -> dict[str, float]:
    groups = {"embed": [], "attn": [], "mlp": [], "unembed": []}
    for name, info in per_param.items():
        if name.startswith("embed.") or name.startswith("pos_embed."):
            groups["embed"].append(info["relative_change"])
        elif ".attn." in name:
            groups["attn"].append(info["relative_change"])
        elif ".mlp." in name:
            groups["mlp"].append(info["relative_change"])
        elif name.startswith("unembed."):
            groups["unembed"].append(info["relative_change"])
    return {f"rel_{g}": float(np.mean(v)) if v else 0.0 for g, v in groups.items()}


def run_horizon_branch(
    ckpt_path: Path,
    split,
    alpha: float,
    pert_seed: int,
    horizon: int,
    device: torch.device,
    ctrl_model: torch.nn.Module | None,
    ctrl_metrics: dict[str, float] | None,
    mode: str = "global",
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

    # Pre-perturbation (if ctrl_model is provided, it's the t+K control; for t+0 we compare to unperturbed ckpt)
    pre_loss, pre_acc = evaluate_loss_and_accuracy(model, x_test, y_test)
    unpert_model = build_model(restored["config"], d_vocab=int(meta["vocab"]), n_ctx=int(meta["n_ctx"])).cpu()
    unpert_model.load_state_dict(restored["checkpoint"]["model_state_dict"])

    pert_info = apply_weight_perturbation(model, alpha=alpha, perturbation_seed=pert_seed, mode=mode)
    t0_loss, t0_acc = evaluate_loss_and_accuracy(model, x_test, y_test)
    t0_func = compute_functional_agreement(model, unpert_model, split.dataset.inputs)
    t0_sub = topk_subspace_dist(model, unpert_model, modulus=modulus)
    grp_norms = group_rel_norms(pert_info["per_param"])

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

    if ctrl_model is None:
        return model.cpu(), {
            "val_loss": end_loss,
            "val_acc": end_acc,
            "dist_irrel": end_di,
            "grad_sym": end_gs,
        }

    end_func = compute_functional_agreement(model, ctrl_model, split.dataset.inputs)
    end_sub = topk_subspace_dist(model, ctrl_model, modulus=modulus)
    kf_b = key_frequencies(embedding_power_spectrum(model, modulus))
    kf_c = key_frequencies(embedding_power_spectrum(ctrl_model, modulus))
    return None, {
        "end_freq_jaccard": jaccard(kf_b, kf_c),
        "end_freqs_branch": "-".join(map(str, sorted(kf_b))),
        "end_freqs_ctrl": "-".join(map(str, sorted(kf_c))),
        "t0_val_acc": t0_acc,
        "t0_delta_val_loss": abs(t0_loss - pre_loss),
        "t0_logit_l2": t0_func["mean_logit_l2"],
        "t0_subspace_dist": t0_sub,
        **grp_norms,
        "end_val_acc": end_acc,
        "end_delta_val_loss": abs(end_loss - ctrl_metrics["val_loss"]),
        "end_logit_l2": end_func["mean_logit_l2"],
        "end_S_func": end_func["functional_agreement"],
        "end_delta_dist_irrel": abs(end_di - ctrl_metrics["dist_irrel"]),
        "end_delta_grad_sym": abs(end_gs - ctrl_metrics["grad_sym"]),
        "end_subspace_dist": end_sub,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run fixed-horizon (K) checkpoint forking.")
    parser.add_argument("--parents", type=str, nargs="+", required=True)
    parser.add_argument("--ckpt-root", type=Path, required=True)
    parser.add_argument("--steps", type=int, nargs="+", default=[50, 150, 500, 5000])
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.05, 0.1, 0.2])
    parser.add_argument("--directions", type=int, default=2)
    parser.add_argument("--horizon", type=int, default=5000)
    parser.add_argument("--mode", type=str, default="global", choices=["global", "tensor_wise"])
    parser.add_argument("--summary-csv", type=Path, required=True)
    parser.add_argument("--pairs", type=str, nargs="*", default=None, help="Only run parent:step pairs")
    parser.add_argument("--accelerator", type=str, default="auto")
    args = parser.parse_args()

    device = resolve_device(args.accelerator)
    args.summary_csv.parent.mkdir(parents=True, exist_ok=True)
    keep = set(args.pairs) if args.pairs else None
    total = len(args.parents) * len(args.steps) * len(args.alphas) * args.directions
    pbar = tqdm(total=total, desc=f"Fixed-horizon K={args.horizon}", unit="branch", dynamic_ncols=True)

    writer = None
    f = args.summary_csv.open("w", newline="", encoding="utf-8")
    try:
        for parent_id in args.parents:
            for fork_step in args.steps:
                if keep is not None and f"{parent_id}:{fork_step}" not in keep:
                    continue
                ckpt_path = args.ckpt_root / parent_id / f"step_{fork_step:06d}.pt"
                ckpt = restore_training_state(ckpt_path, device="cpu")["checkpoint"]
                meta = ckpt["dataset_meta"]
                split = create_fixed_splits(
                    modulus=int(meta["modulus"]),
                    train_fraction=float(meta["train_fraction"]),
                    split_seed=int(meta["split_seed"]),
                )
                ctrl_model, ctrl_metrics = run_horizon_branch(
                    ckpt_path=ckpt_path,
                    split=split,
                    alpha=0.0,
                    pert_seed=0,
                    horizon=args.horizon,
                    device=device,
                    ctrl_model=None,
                    ctrl_metrics=None,
                )

                for alpha in args.alphas:
                    for d_idx in range(args.directions):
                        t0 = time.time()
                        _, res = run_horizon_branch(
                            ckpt_path=ckpt_path,
                            split=split,
                            alpha=alpha,
                            pert_seed=1000 + d_idx,
                            horizon=args.horizon,
                            device=device,
                            ctrl_model=ctrl_model,
                            ctrl_metrics=ctrl_metrics,
                            mode=args.mode,
                        )
                        row = {
                            "parent_id": parent_id,
                            "fork_step": fork_step,
                            "horizon": args.horizon,
                            "alpha": alpha,
                            "direction": d_idx,
                            **res,
                            "elapsed_s": round(time.time() - t0, 2),
                        }
                        if writer is None:
                            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
                            writer.writeheader()
                        writer.writerow(row)
                        f.flush()
                        pbar.update(1)
                        pbar.set_postfix(
                            step=fork_step,
                            alpha=alpha,
                            sub=f"{row['end_subspace_dist']:.4f}",
                            logit=f"{row['end_logit_l2']:.2f}",
                        )
    finally:
        pbar.close()
        f.close()


if __name__ == "__main__":
    main()
