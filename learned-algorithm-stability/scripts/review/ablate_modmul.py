#!/usr/bin/env python3
"""Causal discrete-log Fourier ablation on clean modular-multiplication swaps."""
import copy, csv, sys
import numpy as np, torch

sys.path.insert(0, "scripts/review")
from run_modmul import primitive_root, dlog_power_spectrum, dlog_key_freqs, make_modmul_split
from algostab.forking.perturbations import apply_weight_perturbation
from algostab.models import build_model
from algostab.training.optimizer import build_optimizer_and_scheduler, cross_entropy_high_precision
from algostab.utils.reproducibility import resolve_device, set_seed

P = 59
G = primitive_root(P)
ORDER = [pow(G, i, P) for i in range(P - 1)]  # length 58

def acc_without_dlog(model, freqs, X, Y):
    m = copy.deepcopy(model).cpu().eval()
    with torch.no_grad():
        W = m.embed.W_E.data  # (d_model, 59)
        sub = W[:, ORDER].clone()
        n = torch.arange(P - 1, dtype=sub.dtype)
        for k in freqs:
            for fn in (torch.cos, torch.sin):
                v = fn(2.0 * np.pi * k * n / (P - 1))
                v = v / v.norm()
                sub -= (sub @ v)[:, None] * v[None, :]
        W[:, ORDER] = sub
        return float((m(X)[:, -1, :].argmax(-1) == Y).float().mean())

def main():
    dev = resolve_device("auto")
    cfg = dict(n_layers=1, n_heads=4, d_model=128, act_fn="ReLU", attn_coeff=0.70, lr=1e-3, weight_decay=2.0)
    X_all, Y_all, x_tr, y_tr, _, _ = make_modmul_split(P, 0.8, 0)
    x_tr_d, y_tr_d = x_tr.to(dev), y_tr.to(dev)
    cases = [
        (801, 15, 1),
        (804, 15, 0),
        (805, 15, 0),
    ]
    out_rows = []
    out_path = "outputs/modmul/modmul_ablation.csv"
    for seed, st, d in cases:
        set_seed(seed)
        m = build_model(cfg, d_vocab=P, n_ctx=2).to(dev)
        opt, sch = build_optimizer_and_scheduler(m, cfg)
        for _ in range(st):
            loss = cross_entropy_high_precision(m(x_tr_d)[:, -1, :], y_tr_d)
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        ck_m, ck_o, ck_s = copy.deepcopy(m.state_dict()), copy.deepcopy(opt.state_dict()), copy.deepcopy(sch.state_dict())

        def cont(alpha, pseed):
            mm = build_model(cfg, d_vocab=P, n_ctx=2).to(dev)
            mm.load_state_dict(copy.deepcopy(ck_m))
            oo, ss = build_optimizer_and_scheduler(mm, cfg)
            oo.load_state_dict(copy.deepcopy(ck_o)); ss.load_state_dict(copy.deepcopy(ck_s))
            if alpha > 0:
                apply_weight_perturbation(mm, alpha=alpha, perturbation_seed=pseed, mode="tensor_wise")
            for _ in range(5000):
                loss = cross_entropy_high_precision(mm(x_tr_d)[:, -1, :], y_tr_d)
                oo.zero_grad(); loss.backward(); oo.step(); ss.step()
            return mm.cpu()

        ctrl = cont(0.0, 0)
        br = cont(0.05, 1000 + d)
        fc = dlog_key_freqs(dlog_power_spectrum(ctrl, P))
        fb = dlog_key_freqs(dlog_power_spectrum(br, P))
        bb, cb = acc_without_dlog(br, [], X_all, Y_all), acc_without_dlog(ctrl, [], X_all, Y_all)
        for k in sorted(fb ^ fc):
            out_rows.append(dict(
                seed=seed, step=st, dir=d, only_in="branch" if k in fb else "ctrl", freq=k,
                branch_acc_drop=round(bb - acc_without_dlog(br, [k], X_all, Y_all), 4),
                ctrl_acc_drop=round(cb - acc_without_dlog(ctrl, [k], X_all, Y_all), 4),
                branch_base=round(bb, 4), ctrl_base=round(cb, 4),
            ))
        for k in sorted(fb & fc)[:2]:
            out_rows.append(dict(
                seed=seed, step=st, dir=d, only_in="both", freq=k,
                branch_acc_drop=round(bb - acc_without_dlog(br, [k], X_all, Y_all), 4),
                ctrl_acc_drop=round(cb - acc_without_dlog(ctrl, [k], X_all, Y_all), 4),
                branch_base=round(bb, 4), ctrl_base=round(cb, 4),
            ))
        with open(out_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys())); w.writeheader(); w.writerows(out_rows)
        print(f"Done modmul_seed{seed} s={st} d={d}: fb={sorted(fb)} fc={sorted(fc)}", flush=True)

if __name__ == "__main__":
    main()
