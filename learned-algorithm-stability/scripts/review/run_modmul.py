#!/usr/bin/env python3
"""Second non-addition algorithmic task: modular multiplication (a * b) mod p.
Trains 1-layer ReLU Transformers with the exact same AdamW recipe as modular addition,
saves early checkpoints, and forks at t in {15, 25, 50, 100, 150} (K=5000, alpha=0.05).
Measures subspace_dist, functional agreement S_func, and discrete-log Fourier spectrum flips."""
from __future__ import annotations

import argparse
import copy
import csv
from pathlib import Path
import numpy as np
import torch
from scipy.linalg import subspace_angles

from algostab.forking.perturbations import apply_weight_perturbation
from algostab.models import build_model
from algostab.stability.functional_stability import compute_functional_agreement
from algostab.training.metrics import evaluate_loss_and_accuracy
from algostab.training.optimizer import build_optimizer_and_scheduler, cross_entropy_high_precision
from algostab.utils.reproducibility import resolve_device, set_seed


def primitive_root(p: int) -> int:
    for g in range(2, p):
        if len({pow(g, k, p) for k in range(1, p)}) == p - 1:
            return g
    raise ValueError(f"No primitive root for p={p}")


def dlog_power_spectrum(model: torch.nn.Module, p: int) -> np.ndarray:
    """Fourier power spectrum of W_E over Z_p^* ordered by powers of a primitive root g."""
    g = primitive_root(p)
    order = [pow(g, k, p) for k in range(p - 1)]
    we = model.embed.W_E.detach().cpu().numpy()[:, order]  # (d_model, p-1)
    we_c = we - we.mean(axis=1, keepdims=True)
    fft = np.abs(np.fft.rfft(we_c, axis=1)) ** 2
    pw = fft.mean(axis=0)[1:((p - 1) // 2) + 1]
    return pw / (pw.sum() + 1e-12)


def dlog_key_freqs(sp: np.ndarray, rel_thresh: float = 0.25) -> set[int]:
    mx = float(sp.max())
    if mx <= 0:
        return set()
    return {i + 1 for i, v in enumerate(sp) if v >= rel_thresh * mx}


def jaccard(a: set[int], b: set[int]) -> float:
    return 1.0 if not (a or b) else len(a & b) / len(a | b)


def topk_subspace_dist(ma, mb, p: int, k: int = 8) -> float:
    def _basis(m):
        we = m.embed.W_E.detach().cpu().numpy().T[:p]
        we_c = we - we.mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(we_c, full_matrices=False)
        return vt[:k].T
    return float(1.0 - np.mean(np.cos(subspace_angles(_basis(ma), _basis(mb)))))


def make_modmul_split(p: int, train_frac: float = 0.8, split_seed: int = 0):
    # Use Z_p^* (1..p-1) to avoid trivial 0*x=0 rows dominating early memorization
    xs, ys = [], []
    for a in range(1, p):
        for b in range(1, p):
            xs.append([a, b])
            ys.append((a * b) % p)
    X = torch.tensor(xs, dtype=torch.long)
    Y = torch.tensor(ys, dtype=torch.long)
    g = torch.Generator().manual_seed(split_seed)
    perm = torch.randperm(len(X), generator=g)
    n_tr = int(train_frac * len(X))
    tr_idx, te_idx = perm[:n_tr], perm[n_tr:]
    return X, Y, X[tr_idx], Y[tr_idx], X[te_idx], Y[te_idx]


def clone_opt_state(opt, new_model, cfg):
    new_opt, _ = build_optimizer_and_scheduler(new_model, cfg)
    sd = copy.deepcopy(opt.state_dict())
    new_opt.load_state_dict(sd)
    return new_opt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modulus", type=int, default=59)
    ap.add_argument("--seeds", nargs="+", type=int, default=[801, 802, 803, 804, 805, 806])
    ap.add_argument("--steps", nargs="+", type=int, default=[15, 25, 50, 100, 150])
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--n-dirs", type=int, default=2)
    ap.add_argument("--K", type=int, default=5000)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", default="outputs/modmul/modmul_fork_k5000.csv")
    a = ap.parse_args()

    if a.threads > 0:
        torch.set_num_threads(a.threads)
    dev = resolve_device(a.device)
    p = a.modulus
    cfg = dict(n_layers=1, n_heads=4, d_model=128, act_fn="ReLU", attn_coeff=0.70, lr=1e-3, weight_decay=2.0)
    X_all, Y_all, x_tr, y_tr, x_te, y_te = make_modmul_split(p, 0.8, 0)
    x_tr_d, y_tr_d = x_tr.to(dev), y_tr.to(dev)
    x_te_d, y_te_d = x_te.to(dev), y_te.to(dev)

    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    max_step = max(a.steps)
    target_set = set(a.steps)

    for seed in a.seeds:
        set_seed(seed)
        m = build_model(cfg, d_vocab=p, n_ctx=2).to(dev)
        opt, sch = build_optimizer_and_scheduler(m, cfg)
        ckpts = {}
        for s in range(1, max_step + 1):
            m.train()
            loss = cross_entropy_high_precision(m(x_tr_d)[:, -1, :], y_tr_d)
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
            if s in target_set:
                tr_l, tr_a = evaluate_loss_and_accuracy(m, x_tr_d, y_tr_d)
                va_l, va_a = evaluate_loss_and_accuracy(m, x_te_d, y_te_d)
                ckpts[s] = dict(
                    model=copy.deepcopy(m.state_dict()),
                    opt=copy.deepcopy(opt.state_dict()),
                    sch=copy.deepcopy(sch.state_dict()),
                    tr_loss=float(tr_l), tr_acc=float(tr_a),
                    va_loss=float(va_l), va_acc=float(va_a),
                )
        for st in a.steps:
            ck = ckpts[st]
            def run_one(alpha, pseed):
                mm = build_model(cfg, d_vocab=p, n_ctx=2).to(dev)
                mm.load_state_dict(copy.deepcopy(ck["model"]))
                oo, ss = build_optimizer_and_scheduler(mm, cfg)
                oo.load_state_dict(copy.deepcopy(ck["opt"]))
                ss.load_state_dict(copy.deepcopy(ck["sch"]))
                if alpha > 0:
                    apply_weight_perturbation(mm, alpha=alpha, perturbation_seed=pseed, mode="tensor_wise")
                for _ in range(a.K):
                    mm.train()
                    loss = cross_entropy_high_precision(mm(x_tr_d)[:, -1, :], y_tr_d)
                    oo.zero_grad(); loss.backward(); oo.step(); ss.step()
                mm = mm.cpu()
                el, ea = evaluate_loss_and_accuracy(mm, x_te, y_te)
                return mm, float(el), float(ea)

            ctrl_m, _, ctrl_acc = run_one(0.0, 0)
            ctrl_f = dlog_key_freqs(dlog_power_spectrum(ctrl_m, p))
            for d in range(a.n_dirs):
                bm, bl, ba = run_one(a.alpha, 1000 + d)
                fa = compute_functional_agreement(bm, ctrl_m, X_all)
                sd = topk_subspace_dist(bm, ctrl_m, p)
                bf = dlog_key_freqs(dlog_power_spectrum(bm, p))
                row = dict(
                    parent=f"modmul_seed{seed}", fork_step=st, direction=d, alpha=a.alpha, K=a.K,
                    fork_train_loss=round(ck["tr_loss"], 5), fork_train_acc=round(ck["tr_acc"], 5),
                    fork_val_loss=round(ck["va_loss"], 5), fork_val_acc=round(ck["va_acc"], 5),
                    end_val_loss=round(bl, 6), end_val_acc=round(ba, 5), ctrl_val_acc=round(ctrl_acc, 5),
                    end_S_func=round(float(fa["functional_agreement"]), 5),
                    end_logit_l2=round(float(fa["mean_logit_l2"]), 4),
                    end_subspace_dist=round(sd, 6),
                    end_dlog_jaccard=round(jaccard(bf, ctrl_f), 4),
                    end_freqs_branch="-".join(map(str, sorted(bf))),
                    end_freqs_ctrl="-".join(map(str, sorted(ctrl_f))),
                )
                rows.append(row)
                print(row["parent"], st, d, f"tr_acc={row['fork_train_acc']}", f"end_va={row['end_val_acc']}",
                      f"S_func={row['end_S_func']}", f"sd={row['end_subspace_dist']}", f"J={row['end_dlog_jaccard']}", flush=True)
            with out_path.open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader(); w.writerows(rows)

if __name__ == "__main__":
    main()
