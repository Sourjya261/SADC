#!/usr/bin/env python3
"""Step-0 minibatch-order baseline: two identical initializations differing ONLY in batch order from step 0."""
import argparse, csv, sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from minibatch_replication import CFG, train
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_fixed_horizon import topk_subspace_dist
from algostab.analysis.fourier_analysis import embedding_power_spectrum, key_frequencies, jaccard
from algostab.data import create_fixed_splits
from algostab.models import build_model
from algostab.stability.functional_stability import compute_functional_agreement
from algostab.training.metrics import evaluate_loss_and_accuracy
from algostab.training.optimizer import build_optimizer_and_scheduler
from algostab.utils.reproducibility import resolve_device, set_seed

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(501, 513)))
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--K", type=int, default=5000)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.threads > 0:
        torch.set_num_threads(a.threads)
    dev = resolve_device(a.device)
    split = create_fixed_splits(modulus=59, train_fraction=0.8, split_seed=0)
    x_tr, y_tr = split.x_train.to(dev), split.y_train.to(dev)
    rows = []
    for seed in a.seeds:
        def run_one(bseed):
            set_seed(seed)
            d_vocab = int(split.dataset.inputs.max().item()) + 1
            m = build_model(CFG, d_vocab=d_vocab, n_ctx=split.x_train.shape[1]).to(dev)
            opt, sch = build_optimizer_and_scheduler(m, CFG)
            train(m, opt, sch, x_tr, y_tr, 0, a.K, a.batch, bseed)
            return m.cpu()
        m1 = run_one(seed)
        m2 = run_one(seed + 10000)
        fa = compute_functional_agreement(m1, m2, split.dataset.inputs)
        sd = topk_subspace_dist(m1, m2, 59)
        f1 = key_frequencies(embedding_power_spectrum(m1, 59))
        f2 = key_frequencies(embedding_power_spectrum(m2, 59))
        va1 = evaluate_loss_and_accuracy(m1, split.x_test, split.y_test)[1]
        va2 = evaluate_loss_and_accuracy(m2, split.x_test, split.y_test)[1]
        rows.append(dict(
            seed=seed, val_acc_1=round(float(va1), 5), val_acc_2=round(float(va2), 5),
            S_func=round(float(fa["functional_agreement"]), 5),
            logit_l2=round(float(fa["mean_logit_l2"]), 4),
            subspace_dist=round(float(sd), 6),
            freq_jaccard=round(float(jaccard(f1, f2)), 4),
            freqs_1="-".join(map(str, sorted(f1))),
            freqs_2="-".join(map(str, sorted(f2))),
        ))
        print(rows[-1], flush=True)
        with open(a.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

if __name__ == "__main__":
    main()
