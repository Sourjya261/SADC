#!/usr/bin/env python3
"""Pre-specified: does a fork-point feature predict parent sensitivity? 5 features, 5-fold CV Spearman, permutation p, Bonferroni."""
import csv, sys, collections, statistics as st
import numpy as np, torch
from scipy.stats import spearmanr, rankdata
from algostab.analysis.fourier_analysis import compute_embedding_fourier_metrics
from algostab.models import build_model

STEP = int(sys.argv[1]) if len(sys.argv) > 1 else 50
R = list(csv.DictReader(open("outputs/scale40/fork_timing.csv")))
tgt = collections.defaultdict(list)
for r in R:
    if int(r["fork_step"]) == STEP: tgt[r["parent_id"]].append(float(r["end_subspace_dist"]))
parents = sorted(tgt); y = rankdata([np.mean(tgt[p]) for p in parents])

def feats(p):
    ck = torch.load(f"outputs/scale40/checkpoints/{p}/step_{STEP:06d}.pt", map_location="cpu", weights_only=False)
    m = build_model(ck["config"], d_vocab=int(ck["dataset_meta"]["vocab"]), n_ctx=int(ck["dataset_meta"]["n_ctx"]))
    m.load_state_dict(ck["model_state_dict"])
    f = compute_embedding_fourier_metrics(m, int(ck["dataset_meta"]["modulus"]))
    S = ck["optimizer_state_dict"]["state"]
    mn = sum(float((s["exp_avg"]**2).sum()) for s in S.values())**.5
    vn = sum(float(s["exp_avg_sq"].sqrt().pow(2).sum()) for s in S.values())**.5
    return {"fourier_top1": f["fourier_top1_ratio"], "fourier_topk": f["fourier_topk_ratio"],
            "fourier_entropy": f["fourier_entropy"], "adam_m_over_sqrtv": mn / (vn + 1e-12),
            "param_norm": float(m.parameters_norm())}
F = {p: feats(p) for p in parents}
names = list(F[parents[0]])
rng = np.random.default_rng(0)
idx = rng.permutation(len(parents)); folds = np.array_split(idx, 5)
print(f"step={STEP} n_parents={len(parents)} target=mean end_subspace_dist (K=2000)")
for n in names:
    x = rankdata([F[p][n] for p in parents])
    # out-of-fold rank prediction: linear fit on train folds, predict held-out
    pred = np.zeros(len(x))
    for f in folds:
        tr = np.setdiff1d(idx, f)
        a, b = np.polyfit(x[tr], y[tr], 1); pred[f] = a * x[f] + b
    rho = spearmanr(pred, y)[0]
    null = [spearmanr(pred, rng.permutation(y))[0] for _ in range(5000)]
    p = (1 + sum(v >= rho for v in null)) / 5001  # one-sided: predictions must rank parents in the RIGHT order
    print(f"{n:20s} CV-spearman={rho:+.3f} perm_p={p:.4f} bonf_p={min(1,p*len(names)):.4f} raw_spearman={spearmanr(x,y)[0]:+.3f}")
