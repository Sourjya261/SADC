#!/usr/bin/env python3
"""(a) Are frequencies gained by switched branches runner-ups in the fork-point spectrum?
   (b) Does the fork-point gap between survivors and runner-ups predict parent sensitivity (vs fourier_topk)?"""
import numpy as np, pandas as pd, torch
from scipy.stats import spearmanr
from algostab.analysis.fourier_analysis import embedding_power_spectrum, key_frequencies
from algostab.models import build_model
R = "outputs/scale40/checkpoints"
def spec(p, s):
    ck = torch.load(f"{R}/{p}/step_{s:06d}.pt", map_location="cpu", weights_only=False)
    m = build_model(ck["config"], d_vocab=int(ck["dataset_meta"]["vocab"]), n_ctx=int(ck["dataset_meta"]["n_ctx"]))
    m.load_state_dict(ck["model_state_dict"]); return embedding_power_spectrum(m, int(ck["dataset_meta"]["modulus"]))
P = pd.read_csv("outputs/scale40/persist_k5000.csv")
g = P[P.end_freq_jaccard < 1]; ranks = []
for _, r in g.iterrows():
    sp = spec(r.parent_id, int(r.fork_step)); order = list(np.argsort(sp)[::-1] + 1)
    gained = set(map(int, r.end_freqs_branch.split("-"))) - set(map(int, r.end_freqs_ctrl.split("-")))
    ranks += [order.index(f) + 1 for f in gained]
print(f"(a) n={len(ranks)} gained freqs at K=5000; fork-point power rank: median={np.median(ranks)}, "
      f"in top-8: {np.mean(np.array(ranks)<=8):.2f} (null 8/29={8/29:.2f}), ranks={sorted(ranks)}")
d = pd.read_csv("outputs/scale40/fork_timing.csv")
for s in [25, 50]:
    y = d[d.fork_step == s].groupby("parent_id").end_subspace_dist.mean(); gap = []; topk = []
    for p in y.index:
        sp = spec(p, s); k = len(key_frequencies(spec(p, 20000))); o = np.sort(sp)[::-1]
        gap.append(np.log(o[k - 1] / o[k])); topk.append(o[:5].sum())
    print(f"(b) step {s}: rho(gap_k/k+1, sens)={spearmanr(gap, y)[0]:+.3f} p={spearmanr(gap, y)[1]:.4f}; "
          f"rho(top5, sens)={spearmanr(topk, y)[0]:+.3f}; rho(gap, top5)={spearmanr(gap, topk)[0]:+.3f}")
