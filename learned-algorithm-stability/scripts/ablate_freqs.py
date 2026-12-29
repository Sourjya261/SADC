#!/usr/bin/env python3
"""Causal check: ablate individual Fourier frequencies from W_E in a branch and its control; compare accuracy drops.
Re-creates each branch deterministically (same ckpt, tensor_wise alpha=0.05, pert_seed=1000+direction, K=5000)."""
import argparse, csv, sys, copy
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, "scripts")
from run_fixed_horizon import run_horizon_branch
from algostab.data import create_fixed_splits
from algostab.analysis.fourier_analysis import embedding_power_spectrum, key_frequencies
from algostab.utils.reproducibility import resolve_device

ap = argparse.ArgumentParser()
ap.add_argument("--all", action="store_true", help="Run all persistent J<1 cases instead of sampling.")
ap.add_argument("--out", default="outputs/scale40/ablation.csv")
args = ap.parse_args()

P = 59
dev = resolve_device("auto")
split = create_fixed_splits(modulus=P, train_fraction=0.8, split_seed=0)
A, Bv = np.meshgrid(np.arange(P), np.arange(P), indexing="ij")
X = torch.tensor(np.stack([A.ravel(), Bv.ravel()], 1), dtype=torch.long)
Y = torch.tensor(((A + Bv) % P).ravel())

def acc_without(model, freqs):
    m = copy.deepcopy(model).cpu().eval()
    with torch.no_grad():
        W = m.embed.W_E.data  # (d_model, vocab)
        for k in freqs:
            for f in (np.cos, np.sin):
                v = torch.tensor(f(2 * np.pi * k * np.arange(P) / P), dtype=W.dtype)
                v = v / v.norm()
                W[:, :P] -= (W[:, :P] @ v)[:, None] * v[None, :]
        return float((m(X)[:, -1, :].argmax(-1) == Y).float().mean())

rows = list(csv.DictReader(open("outputs/scale40/persist_k5000.csv")))
S = lambda x: set(int(i) for i in x.split("-")) if x else set()
sel = [r for r in rows if S(r["end_freqs_branch"]) != S(r["end_freqs_ctrl"])]
sw = [r for r in sel if not (S(r["end_freqs_branch"]) <= S(r["end_freqs_ctrl"]) or S(r["end_freqs_branch"]) >= S(r["end_freqs_ctrl"]))]
oth = [r for r in sel if r not in sw]
if not args.all:
    oth = oth[:: max(1, len(sel) // 14)][:8]
cache = {}
out = Path(args.out).open("w", newline="")
w = csv.writer(out); w.writerow(["parent", "step", "dir", "type", "freq_set_only_in", "freq", "branch_acc_drop", "ctrl_acc_drop", "branch_base", "ctrl_base"])
for r in sw + oth:
    pid, st, d = r["parent_id"], int(r["fork_step"]), int(r["direction"])
    ck = Path(f"outputs/scale40/checkpoints/{pid}/step_{st:06d}.pt")
    if (pid, st) not in cache:
        cache[(pid, st)], _ = run_horizon_branch(ck, split, 0.0, 0, 5000, dev, None, None)
    ctrl = cache[(pid, st)]
    br, _ = run_horizon_branch(ck, split, 0.05, 1000 + d, 5000, dev, None, None, mode="tensor_wise")
    fb, fc = key_frequencies(embedding_power_spectrum(br, P)), key_frequencies(embedding_power_spectrum(ctrl, P))
    typ = "swap" if r in sw else "superset/subset"
    bb, cb = acc_without(br, []), acc_without(ctrl, [])
    for k in sorted(fb ^ fc):
        w.writerow([pid, st, d, typ, "branch" if k in fb else "ctrl", k, round(bb - acc_without(br, [k]), 4), round(cb - acc_without(ctrl, [k]), 4), round(bb, 4), round(cb, 4)])
    for k in sorted(fb & fc)[:2]:
        w.writerow([pid, st, d, typ, "both", k, round(bb - acc_without(br, [k]), 4), round(cb - acc_without(ctrl, [k]), 4), round(bb, 4), round(cb, 4)])
    out.flush(); print(pid, st, d, typ, sorted(fb), sorted(fc), flush=True)
