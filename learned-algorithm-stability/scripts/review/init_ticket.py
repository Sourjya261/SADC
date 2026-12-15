#!/usr/bin/env python3
"""Lottery-ticket check: are the final key frequencies already over-represented at init / early steps?
For each parent and step s, compute percentile rank of final key freqs in the step-s spectrum; null = 0.5."""
import numpy as np, torch, glob, os
from scipy.stats import wilcoxon
from algostab.analysis.fourier_analysis import embedding_power_spectrum, key_frequencies
from algostab.models import build_model
def spec(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = build_model(ck["config"], d_vocab=int(ck["dataset_meta"]["vocab"]), n_ctx=int(ck["dataset_meta"]["n_ctx"]))
    m.load_state_dict(ck["model_state_dict"]); return embedding_power_spectrum(m, int(ck["dataset_meta"]["modulus"]))
for root in ["outputs/scale40/checkpoints", "outputs/mod53/checkpoints"]:
    parents = sorted(glob.glob(f"{root}/parent_*"))
    print(f"== {root} ({len(parents)} parents)")
    for s in [0, 25, 50, 100]:
        pct, top = [], []
        for p in parents:
            f = f"{p}/step_{s:06d}.pt"
            if not os.path.exists(f): continue
            fin = key_frequencies(spec(f"{p}/step_020000.pt")); sp = spec(f)
            ranks = sp.argsort().argsort() / (len(sp) - 1)  # 0=lowest,1=highest
            pct.append(np.mean([ranks[k - 1] for k in fin]))
            topk = set(int(i) + 1 for i in np.argsort(sp)[::-1][:len(fin)]); top.append(len(topk & fin) / len(fin))
        if pct:
            nf = len(sp); print(f"  step {s:3d}: mean pctile of final freqs={np.mean(pct):.3f} (null .5, Wilcoxon p={wilcoxon(np.array(pct)-.5).pvalue:.2g}); "
                  f"top-|K| overlap={np.mean(top):.3f} (null≈{np.mean([len(key_frequencies(spec(p+'/step_020000.pt'))) for p in parents[:5]])/nf:.3f})")
