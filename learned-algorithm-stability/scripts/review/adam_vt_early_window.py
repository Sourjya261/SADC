#!/usr/bin/env python3
"""Early-window (step 25/50) Adam v_t test:
  1. Does donor v_t transfer donor frequencies inside the selection window?
  2. How does it compare to scrambled_v (same marginal scale, no alignment)
     and transplant_m (donor momentum)?
  3. Direct causal test of the 2k harmonic clue: boost a target non-winning
     frequency's folded doubled harmonic h = fold(2k mod p) in W_E's exp_avg_sq
     WITHOUT touching any model weights (preserving non-negativity and norm).

Designed for parallel 1-parent-per-process execution.
"""
import argparse
import csv
import sys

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


def load_model(ck_path):
    ck = load_checkpoint(ck_path, map_location="cpu")
    dm = ck["dataset_meta"]
    m = build_model(ck["config"], d_vocab=int(dm["vocab"]), n_ctx=int(dm["n_ctx"]))
    m.load_state_dict(ck["model_state_dict"])
    return m


def pick_top_losing_freq(m_init, m_fin, p):
    """Strongest step-t frequency that is NOT in the unperturbed final key set."""
    sp_init = embedding_power_spectrum(m_init, p)
    fin = key_frequencies(embedding_power_spectrum(m_fin, p))
    order = [int(i) + 1 for i in np.argsort(sp_init)[::-1]]
    for k in order:
        if k not in fin:
            return k
    return order[-1]


def boost_vt_harmonic(v_slice, k_target, p, gamma):
    """Boost the folded doubled harmonic h = min(2k%p, p - 2k%p) in exp_avg_sq[:, :p]
    while preserving non-negativity and Frobenius norm."""
    orig_norm = v_slice.norm()
    orig_dtype = v_slice.dtype
    v = v_slice.detach().cpu().float()
    v_mean = v.mean(dim=1, keepdim=True)
    vc = v - v_mean
    F = torch.fft.rfft(vc, dim=1)
    h = (2 * k_target) % p
    if h > p // 2:
        h = p - h
    F[:, h] = F[:, h] * gamma
    v_new = torch.fft.irfft(F, n=p, dim=1) + v_mean
    v_new = v_new.clamp(min=1e-12)
    new_norm = v_new.norm()
    if new_norm > 0:
        v_new = v_new * (orig_norm.cpu().float() / new_norm)
    return v_new.to(dtype=orig_dtype, device=v_slice.device)


def run_cond(ck_path, cond, donor_ck_path, K, dev, split, seed_scramble, target_k, gamma,
             ctrl_model=None, donor_model=None):
    R = restore_training_state(ck_path, device=dev)
    m, opt, sch = R["model"], R["optimizer"], R["scheduler"]
    p = int(R["dataset_meta"]["modulus"])

    if cond in ("transplant_v", "transplant_m"):
        dstate = load_checkpoint(donor_ck_path, map_location="cpu")["optimizer_state_dict"]["state"]
        key = "exp_avg_sq" if cond == "transplant_v" else "exp_avg"
        for i, (_, q) in enumerate((n, q) for n, q in m.named_parameters() if q.requires_grad):
            opt.state[q][key].copy_(dstate[i][key].to(dev))
    elif cond == "scrambled_v":
        g = torch.Generator(device="cpu").manual_seed(seed_scramble)
        for _, q in ((n, q) for n, q in m.named_parameters() if q.requires_grad):
            v = opt.state[q]["exp_avg_sq"]
            flat = v.detach().cpu().reshape(-1)
            perm = torch.randperm(flat.numel(), generator=g)
            v.copy_(flat[perm].reshape(v.shape).to(dev))
    elif cond == "boost_vt_2k":
        # Parameter 0 is embed.W_E
        for i, (n, q) in enumerate((n, q) for n, q in m.named_parameters() if q.requires_grad):
            if n == "embed.W_E":
                v = opt.state[q]["exp_avg_sq"]
                v[:, :p].copy_(boost_vt_harmonic(v[:, :p], target_k, p, gamma))
                break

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
        denom = float(np.linalg.norm(delta_br) * np.linalg.norm(delta_dn))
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
            target_k=target_k,
            target_in_branch=int(target_k in kf_br),
            target_in_ctrl=int(target_k in kf_ct),
            target_power_branch=round(float(sp_br[target_k - 1]), 5),
            target_power_ctrl=round(float(sp_ct[target_k - 1]), 5),
            end_freqs_ctrl="-".join(map(str, sorted(kf_ct))),
            end_freqs_branch="-".join(map(str, sorted(kf_br))),
            end_freqs_donor="-".join(map(str, sorted(kf_dn))),
        )
    return m, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parent", required=True)
    ap.add_argument("--donor", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--step", type=int, default=25)
    ap.add_argument("--K", type=int, default=5000)
    ap.add_argument("--conds", nargs="+", default=["transplant_v", "scrambled_v", "transplant_m", "boost_vt_2k"])
    ap.add_argument("--gamma", type=float, default=3.0)
    ap.add_argument("--seed-scramble", type=int, default=9000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()

    if args.threads > 0:
        torch.set_num_threads(args.threads)
    dev = resolve_device(args.device)

    ck = f"{args.root}/{args.parent}/step_{args.step:06d}.pt"
    dck = f"{args.root}/{args.donor}/step_{args.step:06d}.pt"
    dck_end = f"{args.root}/{args.donor}/step_005000.pt"
    pck_end = f"{args.root}/{args.parent}/step_005000.pt"

    meta = load_checkpoint(ck, map_location="cpu")
    dm = meta["dataset_meta"]
    p = int(dm["modulus"])
    split = create_fixed_splits(
        modulus=p,
        train_fraction=float(dm["train_fraction"]),
        split_seed=int(dm["split_seed"]),
    )

    m_init = load_model(ck)
    m_fin = load_model(pck_end)
    donor_model = load_model(dck_end)
    target_k = pick_top_losing_freq(m_init, m_fin, p)

    ctrl_model, ctrl_r = run_cond(ck, "control", None, args.K, dev, split, 0, target_k, args.gamma)
    print(dict(parent=args.parent, donor=args.donor, step=args.step, target_k=target_k, **ctrl_r), flush=True)

    rows = []
    for c in args.conds:
        _, r = run_cond(
            ck, c, dck, args.K, dev, split, seed_scramble=args.seed_scramble,
            target_k=target_k, gamma=args.gamma,
            ctrl_model=ctrl_model, donor_model=donor_model,
        )
        row = dict(parent=args.parent, donor=args.donor, step=args.step, **r)
        rows.append(row)
        print(row, flush=True)
        with open(args.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
