#!/usr/bin/env python3
"""Test whether Adam v_t transplantation transfers the donor's circuit identity
or merely disrupts circuit formation via mismatched preconditioner structure.

Runs 3 conditions at step 150 (alpha=0, K=5000):
  1. control: unperturbed resume
  2. transplant_v: copy donor's exp_avg_sq verbatim
  3. scrambled_v: randomly permute entries within each parameter's own exp_avg_sq
     (preserves exact per-tensor marginal distribution & scale, destroys structure)

Records both discrete key-frequency overlap with the donor and continuous
Fourier-spectrum shift correlation with (donor - control).
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
import torch

sys.path.insert(0, "scripts")
from run_stage2_factorial import topk_subspace_dist
from algostab.analysis.fourier_analysis import embedding_power_spectrum, key_frequencies, jaccard
from algostab.data import create_fixed_splits
from algostab.forking.state_restore import load_checkpoint, restore_training_state
from algostab.models import build_model
from algostab.stability.functional_stability import compute_functional_agreement
from algostab.training.metrics import evaluate_loss_and_accuracy
from algostab.training.optimizer import cross_entropy_high_precision
from algostab.utils.reproducibility import resolve_device


def run_cond(ck_path, cond, donor_ck_path, K, dev, split, seed_scramble, ctrl_model=None, donor_model=None):
    R = restore_training_state(ck_path, device=dev)
    m, opt, sch = R["model"], R["optimizer"], R["scheduler"]
    p = int(R["dataset_meta"]["modulus"])
    if cond == "transplant_v":
        dstate = load_checkpoint(donor_ck_path, map_location="cpu")["optimizer_state_dict"]["state"]
        for i, (_, q) in enumerate((n, q) for n, q in m.named_parameters() if q.requires_grad):
            opt.state[q]["exp_avg_sq"].copy_(dstate[i]["exp_avg_sq"].to(dev))
    elif cond == "scrambled_v":
        g = torch.Generator(device="cpu").manual_seed(seed_scramble)
        for _, q in ((n, q) for n, q in m.named_parameters() if q.requires_grad):
            v = opt.state[q]["exp_avg_sq"]
            flat = v.detach().cpu().reshape(-1)
            perm = torch.randperm(flat.numel(), generator=g)
            v.copy_(flat[perm].reshape(v.shape).to(dev))

    x, y = split.x_train.to(dev), split.y_train.to(dev)
    w0 = torch.cat([q.detach().flatten().clone() for q in m.parameters()])
    first = None
    for t in range(K):
        loss = cross_entropy_high_precision(m(x)[:, -1, :], y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sch.step()
        if t == 0:
            w1 = torch.cat([q.detach().flatten() for q in m.parameters()])
            first = float((w1 - w0).norm() / w0.norm())

    m = m.cpu()
    val_acc = float(evaluate_loss_and_accuracy(m, split.x_test, split.y_test)[1])
    out = dict(cond=cond, first_update_rel=round(first, 6), end_val_acc=round(val_acc, 5))

    if ctrl_model is not None and donor_model is not None:
        f = compute_functional_agreement(m, ctrl_model, split.dataset.inputs)
        sp_br = embedding_power_spectrum(m, p)
        sp_ct = embedding_power_spectrum(ctrl_model, p)
        sp_dn = embedding_power_spectrum(donor_model, p)
        kf_br = key_frequencies(sp_br)
        kf_ct = key_frequencies(sp_ct)
        kf_dn = key_frequencies(sp_dn)

        gained = kf_br - kf_ct
        lost = kf_ct - kf_br
        delta_br = sp_br - sp_ct
        delta_dn = sp_dn - sp_ct
        # Pearson cosine / correlation between branch shift and donor direction
        denom = (np.linalg.norm(delta_br) * np.linalg.norm(delta_dn))
        cos_to_donor = float(np.dot(delta_br, delta_dn) / denom) if denom > 1e-12 else 0.0
        rho_to_donor = float(spearmanr(delta_br, delta_dn).statistic) if denom > 1e-12 else 0.0

        out.update(
            end_S_func=round(float(f["functional_agreement"]), 5),
            end_logit_l2=round(float(f["mean_logit_l2"]), 4),
            end_subspace_dist=round(float(topk_subspace_dist(m, ctrl_model, p)), 6),
            end_sd_to_donor=round(float(topk_subspace_dist(m, donor_model, p)), 6),
            ctrl_sd_to_donor=round(float(topk_subspace_dist(ctrl_model, donor_model, p)), 6),
            jaccard_to_ctrl=round(float(jaccard(kf_br, kf_ct)), 4),
            jaccard_to_donor=round(float(jaccard(kf_br, kf_dn)), 4),
            ctrl_jaccard_to_donor=round(float(jaccard(kf_ct, kf_dn)), 4),
            n_gained=len(gained),
            n_gained_in_donor=len(gained & kf_dn),
            n_lost=len(lost),
            n_lost_in_donor=len(lost & kf_dn),
            delta_spec_cos_to_donor=round(cos_to_donor, 4),
            delta_spec_rho_to_donor=round(rho_to_donor, 4),
            end_freqs_ctrl="-".join(map(str, sorted(kf_ct))),
            end_freqs_branch="-".join(map(str, sorted(kf_br))),
            end_freqs_donor="-".join(map(str, sorted(kf_dn))),
        )
    return m, out


def load_model(ck_path):
    ck = load_checkpoint(ck_path, map_location="cpu")
    dm = ck["dataset_meta"]
    m = build_model(ck["config"], d_vocab=int(dm["vocab"]), n_ctx=int(dm["n_ctx"]))
    m.load_state_dict(ck["model_state_dict"])
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parents", nargs="+", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--step", type=int, default=150)
    ap.add_argument("--K", type=int, default=5000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()

    if args.threads > 0:
        torch.set_num_threads(args.threads)
    dev = resolve_device(args.device)
    rows = []

    for i, par in enumerate(args.parents):
        donor = args.parents[(i + 1) % len(args.parents)]
        ck = f"{args.root}/{par}/step_{args.step:06d}.pt"
        dck = f"{args.root}/{donor}/step_{args.step:06d}.pt"
        # Compare against donor's step_005000.pt (matched post-cleanup horizon to step 150 + K=5000)
        dck_end = f"{args.root}/{donor}/step_005000.pt"
        meta = load_checkpoint(ck, map_location="cpu")
        dm = meta["dataset_meta"]
        split = create_fixed_splits(
            modulus=int(dm["modulus"]),
            train_fraction=float(dm["train_fraction"]),
            split_seed=int(dm["split_seed"]),
        )
        donor_model = load_model(dck_end)
        ctrl_model, ctrl_r = run_cond(ck, "control", None, args.K, dev, split, 0)
        print(dict(parent=par, donor=donor, step=args.step, **ctrl_r), flush=True)
        for c in ["transplant_v", "scrambled_v"]:
            _, r = run_cond(
                ck, c, dck, args.K, dev, split, seed_scramble=9000 + i * 17,
                ctrl_model=ctrl_model, donor_model=donor_model,
            )
            row = dict(parent=par, donor=donor, step=args.step, **r)
            rows.append(row)
            print(row, flush=True)
            with open(args.out, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)


if __name__ == "__main__":
    main()
