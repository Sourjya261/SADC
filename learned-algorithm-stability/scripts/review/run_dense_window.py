#!/usr/bin/env python3
"""Dense early-window forking sweep (steps 10..150, K=5000, tensor_wise alpha=0.05).
Records fork-point train_acc, train_loss, val_acc, val_loss alongside end divergence
so switching probability can be plotted against both step and training progress."""
from __future__ import annotations

import argparse
import csv
import glob
import sys
from pathlib import Path

import torch

sys.path.insert(0, "scripts")
from run_fixed_horizon import topk_subspace_dist
from algostab.analysis.fourier_analysis import embedding_power_spectrum, key_frequencies, jaccard
from algostab.data import create_fixed_splits
from algostab.forking.perturbations import apply_weight_perturbation
from algostab.forking.state_restore import load_checkpoint, restore_training_state
from algostab.stability.functional_stability import compute_functional_agreement
from algostab.training.metrics import evaluate_loss_and_accuracy
from algostab.training.optimizer import cross_entropy_high_precision
from algostab.utils.reproducibility import resolve_device


def run_branch(ck: Path, split, alpha: float, pert_seed: int, K: int, dev: torch.device, mode: str = "tensor_wise"):
    R = restore_training_state(ck, device=dev)
    m, opt, sch = R["model"], R["optimizer"], R["scheduler"]
    p = int(R["dataset_meta"]["modulus"])
    x_tr, y_tr = split.x_train.to(dev), split.y_train.to(dev)
    x_te, y_te = split.x_test.to(dev), split.y_test.to(dev)

    tr_loss, tr_acc = evaluate_loss_and_accuracy(m, x_tr, y_tr)
    va_loss, va_acc = evaluate_loss_and_accuracy(m, x_te, y_te)
    if alpha > 0:
        apply_weight_perturbation(m, alpha=alpha, perturbation_seed=pert_seed, mode=mode)
    for _ in range(K):
        m.train()
        loss = cross_entropy_high_precision(m(x_tr)[:, -1, :], y_tr)
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    m = m.cpu()
    end_va_loss, end_va_acc = evaluate_loss_and_accuracy(m, split.x_test, split.y_test)
    freqs = key_frequencies(embedding_power_spectrum(m, p))
    return m, freqs, dict(
        fork_train_loss=round(float(tr_loss), 5),
        fork_train_acc=round(float(tr_acc), 5),
        fork_val_loss=round(float(va_loss), 5),
        fork_val_acc=round(float(va_acc), 5),
        end_val_loss=round(float(end_va_loss), 6),
        end_val_acc=round(float(end_va_acc), 5),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-root", default="outputs/dense_window/checkpoints")
    ap.add_argument("--steps", nargs="+", type=int, default=[10, 15, 20, 25, 35, 50, 65, 80, 100, 150])
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--n-dirs", type=int, default=2)
    ap.add_argument("--K", type=int, default=5000)
    ap.add_argument("--out", default="outputs/dense_window/dense_window_k5000.csv")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--parents", nargs="*", default=None)
    a = ap.parse_args()

    if a.threads > 0:
        torch.set_num_threads(a.threads)
    dev = resolve_device(a.device)
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    done = set()
    if out_path.exists():
        with out_path.open("r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
            done = {(r["parent"], int(r["fork_step"]), int(r["direction"])) for r in rows}

    parents = sorted(glob.glob(f"{a.ckpt_root}/parent_*"))
    if a.parents:
        keep = set(a.parents)
        parents = [p for p in parents if Path(p).name in keep]
    for pdir in parents:
        par = Path(pdir).name
        for st in a.steps:
            ck = Path(pdir) / f"step_{st:06d}.pt"
            if not ck.exists():
                continue
            needed = [d for d in range(a.n_dirs) if (par, st, d) not in done]
            if not needed:
                continue
            meta = load_checkpoint(ck, map_location="cpu")
            dm = meta["dataset_meta"]
            p = int(dm["modulus"])
            split = create_fixed_splits(modulus=p, train_fraction=float(dm["train_fraction"]), split_seed=int(dm["split_seed"]))
            ctrl_m, ctrl_freqs, _ = run_branch(ck, split, 0.0, 0, a.K, dev)
            for d in needed:
                bm, bfreqs, binfo = run_branch(ck, split, a.alpha, 1000 + d, a.K, dev)
                fa = compute_functional_agreement(bm, ctrl_m, split.dataset.inputs)
                sd = topk_subspace_dist(bm, ctrl_m, p)
                j = jaccard(bfreqs, ctrl_freqs)
                row = dict(
                    parent=par,
                    fork_step=st,
                    direction=d,
                    alpha=a.alpha,
                    K=a.K,
                    **binfo,
                    end_S_func=round(float(fa["functional_agreement"]), 5),
                    end_logit_l2=round(float(fa["mean_logit_l2"]), 4),
                    end_subspace_dist=round(float(sd), 6),
                    end_freq_jaccard=round(float(j), 4),
                    end_freqs_branch="-".join(map(str, sorted(bfreqs))),
                    end_freqs_ctrl="-".join(map(str, sorted(ctrl_freqs))),
                )
                rows.append(row)
                done.add((par, st, d))
                print(par, st, d, f"tr_acc={row['fork_train_acc']}", f"sd={row['end_subspace_dist']}", f"J={row['end_freq_jaccard']}", flush=True)
            with out_path.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)


if __name__ == "__main__":
    main()
