#!/usr/bin/env python3
"""Causal single-frequency W_E ablation on 2-layer Transformer swaps."""
import argparse, csv, copy, sys
from pathlib import Path
import numpy as np, torch

sys.path.insert(0, "scripts")
from run_dense_window import run_branch
from algostab.data import create_fixed_splits
from algostab.analysis.fourier_analysis import embedding_power_spectrum, key_frequencies
from algostab.utils.reproducibility import resolve_device

P = 59

def acc_without(model, freqs, X, Y):
    m = copy.deepcopy(model).cpu().eval()
    with torch.no_grad():
        W = m.embed.W_E.data
        for k in freqs:
            for fn in (np.cos, np.sin):
                v = torch.tensor(fn(2 * np.pi * k * np.arange(P) / P), dtype=W.dtype)
                v = v / v.norm()
                W[:, :P] -= (W[:, :P] @ v)[:, None] * v[None, :]
        return float((m(X)[:, -1, :].argmax(-1) == Y).float().mean())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-csv", default="outputs/twolayer/twolayer_all_80.csv")
    ap.add_argument("--ckpt-root", default="outputs/twolayer/checkpoints")
    ap.add_argument("--out", default="outputs/twolayer/twolayer_ablation.csv")
    ap.add_argument("--max-cases", type=int, default=6)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    if a.threads > 0:
        torch.set_num_threads(a.threads)
    dev = resolve_device(a.device)
    split = create_fixed_splits(modulus=P, train_fraction=0.8, split_seed=0)
    A, Bv = np.meshgrid(np.arange(P), np.arange(P), indexing="ij")
    X = torch.tensor(np.stack([A.ravel(), Bv.ravel()], 1), dtype=torch.long)
    Y = torch.tensor(((A + Bv) % P).ravel())

    rows = list(csv.DictReader(open(a.in_csv)))
    S = lambda s: set(int(i) for i in s.split("-")) if s else set()
    # Select clean swaps first (neither subset nor superset), sorted by largest subspace_dist
    sw = [r for r in rows if float(r["end_freq_jaccard"]) < 1.0
          and not (S(r["end_freqs_branch"]) <= S(r["end_freqs_ctrl"]) or S(r["end_freqs_branch"]) >= S(r["end_freqs_ctrl"]))]
    sw.sort(key=lambda r: -float(r["end_subspace_dist"]))
    # Deduplicate by (parent, end_freqs_branch, end_freqs_ctrl)
    seen, sel = set(), []
    for r in sw:
        key = (r["parent"], r["end_freqs_branch"], r["end_freqs_ctrl"])
        if key in seen:
            continue
        seen.add(key)
        sel.append(r)
        if len(sel) >= a.max_cases:
            break

    cache = {}
    out_rows = []
    for r in sel:
        pid, st, d, K = r["parent"], int(r["fork_step"]), int(r["direction"]), int(r["K"])
        ck = Path(a.ckpt_root) / pid / f"step_{st:06d}.pt"
        if (pid, st) not in cache:
            cache[(pid, st)], _, _ = run_branch(ck, split, 0.0, 0, K, dev)
        ctrl = cache[(pid, st)]
        br, _, _ = run_branch(ck, split, float(r["alpha"]), 1000 + d, K, dev)
        fb = key_frequencies(embedding_power_spectrum(br, P))
        fc = key_frequencies(embedding_power_spectrum(ctrl, P))
        bb, cb = acc_without(br, [], X, Y), acc_without(ctrl, [], X, Y)
        for k in sorted(fb ^ fc):
            out_rows.append(dict(
                parent=pid, step=st, dir=d, freq_set_only_in="branch" if k in fb else "ctrl",
                freq=k, branch_acc_drop=round(bb - acc_without(br, [k], X, Y), 4),
                ctrl_acc_drop=round(cb - acc_without(ctrl, [k], X, Y), 4),
                branch_base=round(bb, 4), ctrl_base=round(cb, 4),
            ))
        for k in sorted(fb & fc)[:2]:
            out_rows.append(dict(
                parent=pid, step=st, dir=d, freq_set_only_in="both",
                freq=k, branch_acc_drop=round(bb - acc_without(br, [k], X, Y), 4),
                ctrl_acc_drop=round(cb - acc_without(ctrl, [k], X, Y), 4),
                branch_base=round(bb, 4), ctrl_base=round(cb, 4),
            ))
        with open(a.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
            w.writeheader(); w.writerows(out_rows)
        print(f"Done {pid} s={st} d={d}: fb={sorted(fb)} fc={sorted(fc)}", flush=True)

if __name__ == "__main__":
    main()
