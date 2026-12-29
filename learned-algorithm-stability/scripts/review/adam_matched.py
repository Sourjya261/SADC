#!/usr/bin/env python3
"""Matched Adam-state controls (alpha=0). Conditions:
  control       exact state
  zero_both     original paper condition: m=v=0, step kept (sign-like kick)
  zero_m        m=0, v kept (removes momentum memory, no oversized first update)
  zero_v        v=0, m kept (removes second-moment preconditioner only)
  fresh         m=v=0 and step=0 (true fresh optimizer, as when resuming without state)
  transplant    m,v from a different parent at the same step (right scale, wrong history)
  transplant_m  m from donor, own v kept
  transplant_v  v from donor, own m kept
Reports first-update relative size and end divergence vs control after K steps."""
import argparse, csv, sys, torch
sys.path.insert(0, "scripts")
from run_stage2_factorial import topk_subspace_dist
from algostab.data import create_fixed_splits
from algostab.forking.state_restore import restore_training_state, load_checkpoint
from algostab.stability.functional_stability import compute_functional_agreement
from algostab.training.metrics import evaluate_loss_and_accuracy
from algostab.training.optimizer import cross_entropy_high_precision
from algostab.utils.reproducibility import resolve_device
from algostab.analysis.fourier_analysis import embedding_power_spectrum, key_frequencies, jaccard

def run(ck, cond, donor, K, dev, split, ctrl=None):
    R = restore_training_state(ck, device=dev); m, opt, sch = R["model"], R["optimizer"], R["scheduler"]
    p = int(R["dataset_meta"]["modulus"])
    if cond != "control":
        dstate = load_checkpoint(donor, map_location="cpu")["optimizer_state_dict"]["state"] if cond in ("transplant", "transplant_m", "transplant_v") else None
        params = [q for g in opt.param_groups for q in g["params"]]
        for i, q in enumerate(params):
            st = opt.state[q]
            if cond in ("zero_both", "zero_m", "fresh"): st["exp_avg"].zero_()
            if cond in ("zero_both", "zero_v", "fresh"): st["exp_avg_sq"].zero_()
            if cond == "fresh": st["step"] = torch.zeros_like(st["step"])
            if cond in ("transplant", "transplant_m", "transplant_v"):
                ds = dstate[i]; assert ds["exp_avg"].shape == st["exp_avg"].shape
                if cond in ("transplant", "transplant_m"): st["exp_avg"].copy_(ds["exp_avg"].to(dev))
                if cond in ("transplant", "transplant_v"): st["exp_avg_sq"].copy_(ds["exp_avg_sq"].to(dev))
    x, y = split.x_train.to(dev), split.y_train.to(dev)
    w0 = torch.cat([q.detach().flatten().clone() for q in m.parameters()]); first = None
    for t in range(K):
        loss = cross_entropy_high_precision(m(x)[:, -1, :], y); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if t == 0:
            w1 = torch.cat([q.detach().flatten() for q in m.parameters()]); first = float((w1 - w0).norm() / w0.norm())
    m = m.cpu(); out = dict(cond=cond, first_update_rel=first, end_val_acc=evaluate_loss_and_accuracy(m, split.x_test, split.y_test)[1])
    if ctrl is not None:
        f = compute_functional_agreement(m, ctrl, split.dataset.inputs)
        out.update(end_S_func=f["functional_agreement"], end_logit_l2=f["mean_logit_l2"], end_subspace_dist=topk_subspace_dist(m, ctrl, p),
                   end_freq_jaccard=jaccard(key_frequencies(embedding_power_spectrum(m, p)), key_frequencies(embedding_power_spectrum(ctrl, p))))
    return m, out

ap = argparse.ArgumentParser(); ap.add_argument("--parents", nargs="+"); ap.add_argument("--root", default="outputs/confirmatory/checkpoints")
ap.add_argument("--steps", nargs="+", type=int, default=[150, 500]); ap.add_argument("--K", type=int, default=5000); ap.add_argument("--out")
ap.add_argument("--conds", nargs="+", default=["zero_both", "zero_m", "fresh", "transplant"])
a = ap.parse_args(); dev = resolve_device("auto"); rows = []
for i, par in enumerate(a.parents):
    donor_par = a.parents[(i + 1) % len(a.parents)]
    for s in a.steps:
        ck = f"{a.root}/{par}/step_{s:06d}.pt"; donor = f"{a.root}/{donor_par}/step_{s:06d}.pt"
        meta = load_checkpoint(ck, map_location="cpu")
        dm = meta["dataset_meta"]; split = create_fixed_splits(modulus=int(dm["modulus"]), train_fraction=float(dm["train_fraction"]), split_seed=int(dm["split_seed"]))
        ctrl, r = run(ck, "control", None, a.K, dev, split); rows.append(dict(parent=par, step=s, **r))
        for c in a.conds:
            _, r = run(ck, c, donor, a.K, dev, split, ctrl); rows.append(dict(parent=par, step=s, **r)); print(rows[-1], flush=True)
        with open(a.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=sorted({k for r in rows for k in r})); w.writeheader(); w.writerows(rows)
