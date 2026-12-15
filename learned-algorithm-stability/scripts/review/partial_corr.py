#!/usr/bin/env python3
"""Does step-50 fourier_topk predict sensitivity beyond learning speed? Rank partial correlations."""
import glob, numpy as np, pandas as pd, torch
from scipy.stats import spearmanr, rankdata
from algostab.analysis.fourier_analysis import compute_embedding_fourier_metrics
from algostab.models import build_model

STEP = 50
d = pd.read_csv("outputs/scale40/fork_timing.csv")
y = d[d.fork_step == STEP].groupby("parent_id").end_subspace_dist.mean()
rows = {}
for p in y.index:
    ck = torch.load(f"outputs/scale40/checkpoints/{p}/step_{STEP:06d}.pt", map_location="cpu", weights_only=False)
    m = build_model(ck["config"], d_vocab=int(ck["dataset_meta"]["vocab"]), n_ctx=int(ck["dataset_meta"]["n_ctx"]))
    m.load_state_dict(ck["model_state_dict"])
    f = compute_embedding_fourier_metrics(m, int(ck["dataset_meta"]["modulus"]))
    mt = pd.read_csv(f"outputs/scale40/metrics/{p}_metrics.csv").set_index("step")
    rows[p] = dict(fourier_topk=f["fourier_topk_ratio"], train_acc50=mt.loc[50, "train_acc"],
                   train_loss50=mt.loc[50, "train_loss"], val_acc100=mt.loc[100, "val_acc"],
                   grok_step=mt[mt.val_acc >= 0.99].index.min())
X = pd.DataFrame(rows).T.astype(float); X["y"] = y

def resid(a, b):  # rank-residualize a on b (multiple columns allowed)
    A = rankdata(a); B = np.column_stack([np.ones(len(a))] + [rankdata(c) for c in np.atleast_2d(b)])
    return A - B @ np.linalg.lstsq(B, A, rcond=None)[0]

rng = np.random.default_rng(0)
def pcorr(x, y, z):
    rx, ry = resid(x, z), resid(y, z); r = np.corrcoef(rx, ry)[0, 1]
    null = [np.corrcoef(rx, rng.permutation(ry))[0, 1] for _ in range(5000)]
    return r, (1 + sum(abs(v) >= abs(r) for v in null)) / 5001

print("raw Spearman with sensitivity:")
for c in X.columns[:-1]: print(f"  {c:13s} rho={spearmanr(X[c], X.y)[0]:+.3f} p={spearmanr(X[c], X.y)[1]:.4f}")
print("corr(fourier_topk, speed proxies):")
for c in ["train_acc50", "train_loss50", "val_acc100", "grok_step"]: print(f"  {c:13s} rho={spearmanr(X.fourier_topk, X[c])[0]:+.3f}")
print("partial rank corr(fourier_topk, sensitivity | control):")
for z in ["train_acc50", "train_loss50", "val_acc100", "grok_step"]:
    print(f"  | {z:13s} r={pcorr(X.fourier_topk, X.y, [X[z]])[0]:+.3f} p={pcorr(X.fourier_topk, X.y, [X[z]])[1]:.4f}")
print(f"  | all four      r,p={pcorr(X.fourier_topk, X.y, [X[c] for c in ['train_acc50','train_loss50','val_acc100','grok_step']])}")
print("reverse: partial(val_acc100, sens | fourier_topk) =", pcorr(X.val_acc100, X.y, [X.fourier_topk]))
X.to_csv("outputs/scale40/review_partial_corr_features.csv")
