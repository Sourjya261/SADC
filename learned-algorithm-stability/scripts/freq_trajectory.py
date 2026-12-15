#!/usr/bin/env python3
"""Unperturbed parents: do key Fourier frequencies at early steps match those at step 20000?"""
import sys, glob, re
from pathlib import Path
import torch
from algostab.analysis.fourier_analysis import embedding_power_spectrum, key_frequencies, jaccard
from algostab.models import build_model

def load(p):
    ck = torch.load(p, map_location="cpu", weights_only=False)
    m = build_model(ck["config"], d_vocab=int(ck["dataset_meta"]["vocab"]), n_ctx=int(ck["dataset_meta"]["n_ctx"]))
    m.load_state_dict(ck["model_state_dict"]); return m, int(ck["dataset_meta"]["modulus"])

for root in sys.argv[1:]:
    for d in sorted(Path(root).glob("parent_*")):
        ks = {}
        for p in sorted(d.glob("step_*.pt")):
            s = int(re.search(r"step_(\d+)", p.name).group(1))
            if s in (0,25,50,75,100,150,500,5000,20000):
                m, mod = load(p); ks[s] = key_frequencies(embedding_power_spectrum(m, mod))
        fin = ks.get(20000)
        row = " ".join(f"{s}:{jaccard(k,fin):.2f}" for s,k in sorted(ks.items()) if s!=20000)
        print(d.name, "final", sorted(fin) if fin else None, "| J(step,final)", row)
