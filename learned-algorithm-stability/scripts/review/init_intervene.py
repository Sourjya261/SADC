#!/usr/bin/env python3
"""Controlled step-0 initialization intervention on W_E Fourier amplitude.
Boosts the top non-winning frequency k_target in W_E[:, :p] by factor gamma while
preserving ||W_E[:, :p]||_F, then trains K=5000 steps and tests if k_target wins."""
import argparse, csv, glob, sys
import numpy as np, torch
sys.path.insert(0, "scripts")
from run_stage2_factorial import topk_subspace_dist
from algostab.data import create_fixed_splits
from algostab.forking.state_restore import restore_training_state, load_checkpoint
from algostab.stability.functional_stability import compute_functional_agreement
from algostab.training.metrics import evaluate_loss_and_accuracy
from algostab.training.optimizer import cross_entropy_high_precision
from algostab.utils.reproducibility import resolve_device
from algostab.analysis.fourier_analysis import embedding_power_spectrum, key_frequencies, jaccard

def boost_freq_preserve_norm(model, p, k, gamma):
    if gamma == 1.0:
        return
    with torch.no_grad():
        W = model.embed.W_E.data[:, :p]
        orig_norm = W.norm()
        n = torch.arange(p, device=W.device, dtype=W.dtype)
        for fn in (torch.cos, torch.sin):
            v = fn(2.0 * np.pi * k * n / p)
            v = v / v.norm()
            proj = (W @ v)[:, None] * v[None, :]
            W.add_((gamma - 1.0) * proj)
        W.mul_(orig_norm / W.norm())

def train_from_step0(ck0, p, k_target, gamma, K, dev, split):
    R = restore_training_state(ck0, device=dev)
    m, opt, sch = R["model"], R["optimizer"], R["scheduler"]
    boost_freq_preserve_norm(m, p, k_target, gamma)
    x, y = split.x_train.to(dev), split.y_train.to(dev)
    for _ in range(K):
        loss = cross_entropy_high_precision(m(x)[:, -1, :], y)
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    m = m.cpu()
    val_acc = evaluate_loss_and_accuracy(m, split.x_test, split.y_test)[1]
    freqs = key_frequencies(embedding_power_spectrum(m, p))
    return m, val_acc, freqs

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="outputs/scale40/checkpoints")
    ap.add_argument("--n-parents", type=int, default=12)
    ap.add_argument("--gammas", nargs="+", type=float, default=[1.0, 2.0, 3.0])
    ap.add_argument("--K", type=int, default=5000)
    ap.add_argument("--pick", choices=["top", "bottom"], default="top")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--out", default="outputs/scale40/review_init_intervene.csv")
    a = ap.parse_args()
    if a.threads > 0:
        torch.set_num_threads(a.threads)
    dev = resolve_device(a.device)
    parents = sorted(glob.glob(f"{a.root}/parent_*"))[:a.n_parents]
    rows = []
    for pdir in parents:
        par = pdir.split("/")[-1]
        ck0 = f"{pdir}/step_000000.pt"
        meta = load_checkpoint(ck0, map_location="cpu")
        dm = meta["dataset_meta"]
        p = int(dm["modulus"])
        split = create_fixed_splits(modulus=p, train_fraction=float(dm["train_fraction"]), split_seed=int(dm["split_seed"]))
        ctrl_m, ctrl_acc, ctrl_freqs = train_from_step0(ck0, p, 1, 1.0, a.K, dev, split)
        sp0 = embedding_power_spectrum(restore_training_state(ck0, device="cpu")["model"], p)
        order0 = [int(i) + 1 for i in np.argsort(sp0)[::-1]]
        if a.pick == "top":
            k_target = next(k for k in order0 if k not in ctrl_freqs)
        else:
            k_target = next(k for k in reversed(order0) if k not in ctrl_freqs)
        rows.append(dict(parent=par, pick=a.pick, gamma=1.0, k_target=k_target, target_won=int(k_target in ctrl_freqs),
                         val_acc=round(ctrl_acc, 4), S_func=1.0, subspace_dist=0.0, freq_jaccard=1.0,
                         end_freqs="-".join(map(str, sorted(ctrl_freqs)))))
        for g in a.gammas:
            if g == 1.0:
                continue
            bm, bacc, bfreqs = train_from_step0(ck0, p, k_target, g, a.K, dev, split)
            fa = compute_functional_agreement(bm, ctrl_m, split.dataset.inputs)
            sd = topk_subspace_dist(bm, ctrl_m, p)
            j = jaccard(bfreqs, ctrl_freqs)
            rows.append(dict(parent=par, pick=a.pick, gamma=g, k_target=k_target, target_won=int(k_target in bfreqs),
                             val_acc=round(bacc, 4), S_func=round(fa["functional_agreement"], 4),
                             subspace_dist=round(sd, 6), freq_jaccard=round(j, 4),
                             end_freqs="-".join(map(str, sorted(bfreqs)))))
            print(rows[-1], flush=True)
        with open(a.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

if __name__ == "__main__":
    main()
