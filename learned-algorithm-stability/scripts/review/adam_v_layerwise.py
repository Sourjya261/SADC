#!/usr/bin/env python3
"""Layer-wise Adam v_t transplant + N=10 v_t vs m_t isolation at step 150.
Also dumps Fourier spectrum correlation between W_E's v_t buffer and final key freqs."""
import argparse, csv, sys
from pathlib import Path
import numpy as np, torch

sys.path.insert(0, "scripts")
from run_stage2_factorial import topk_subspace_dist
from algostab.data import create_fixed_splits
from algostab.forking.state_restore import restore_training_state, load_checkpoint
from algostab.stability.functional_stability import compute_functional_agreement
from algostab.training.metrics import evaluate_loss_and_accuracy
from algostab.training.optimizer import cross_entropy_high_precision
from algostab.utils.reproducibility import resolve_device
from algostab.analysis.fourier_analysis import embedding_power_spectrum, key_frequencies, jaccard

def param_group_of(name: str) -> str:
    if name.startswith("embed.") or name.startswith("pos_embed."):
        return "embed"
    if ".attn." in name:
        return "attn"
    if ".mlp." in name:
        return "mlp"
    if name.startswith("unembed."):
        return "unembed"
    return "other"

def run_cond(ck, cond, donor, K, dev, split, ctrl=None):
    R = restore_training_state(ck, device=dev)
    m, opt, sch = R["model"], R["optimizer"], R["scheduler"]
    p = int(R["dataset_meta"]["modulus"])
    if cond != "control":
        dstate = load_checkpoint(donor, map_location="cpu")["optimizer_state_dict"]["state"]
        names_and_params = [(n, q) for n, q in m.named_parameters() if q.requires_grad]
        for i, (name, q) in enumerate(names_and_params):
            st = opt.state[q]
            ds = dstate[i]
            grp = param_group_of(name)
            if cond == "transplant_m":
                st["exp_avg"].copy_(ds["exp_avg"].to(dev))
            elif cond == "transplant_v":
                st["exp_avg_sq"].copy_(ds["exp_avg_sq"].to(dev))
            elif cond.startswith("transplant_v_"):
                target_grp = cond.split("transplant_v_")[1]
                if grp == target_grp:
                    st["exp_avg_sq"].copy_(ds["exp_avg_sq"].to(dev))
    x, y = split.x_train.to(dev), split.y_train.to(dev)
    w0 = torch.cat([q.detach().flatten().clone() for q in m.parameters()])
    first = None
    for t in range(K):
        loss = cross_entropy_high_precision(m(x)[:, -1, :], y)
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if t == 0:
            w1 = torch.cat([q.detach().flatten() for q in m.parameters()])
            first = float((w1 - w0).norm() / w0.norm())
    m = m.cpu()
    out = dict(cond=cond, first_update_rel=round(first, 6),
               end_val_acc=round(evaluate_loss_and_accuracy(m, split.x_test, split.y_test)[1], 5))
    if ctrl is not None:
        f = compute_functional_agreement(m, ctrl, split.dataset.inputs)
        out.update(
            end_S_func=round(float(f["functional_agreement"]), 5),
            end_logit_l2=round(float(f["mean_logit_l2"]), 4),
            end_subspace_dist=round(float(topk_subspace_dist(m, ctrl, p)), 6),
            end_freq_jaccard=round(float(jaccard(
                key_frequencies(embedding_power_spectrum(m, p)),
                key_frequencies(embedding_power_spectrum(ctrl, p)),
            )), 4),
        )
    return m, out

def analyze_vt_spectrum(parents, root, step, out_csv):
    """Compare Fourier power of W_E's Adam v_t buffer at step 150 with final key frequencies."""
    rows = []
    for par in parents:
        ck = load_checkpoint(f"{root}/{par}/step_{step:06d}.pt", map_location="cpu")
        ck_fin = load_checkpoint(f"{root}/{par}/step_020000.pt", map_location="cpu")
        p = int(ck["dataset_meta"]["modulus"])
        # Build temp model to read parameter order and final key freqs
        from algostab.models import build_model
        m_fin = build_model(ck_fin["config"], d_vocab=int(ck_fin["dataset_meta"]["vocab"]), n_ctx=int(ck_fin["dataset_meta"]["n_ctx"]))
        m_fin.load_state_dict(ck_fin["model_state_dict"])
        fin_freqs = key_frequencies(embedding_power_spectrum(m_fin, p))
        m_st = build_model(ck["config"], d_vocab=int(ck["dataset_meta"]["vocab"]), n_ctx=int(ck["dataset_meta"]["n_ctx"]))
        m_st.load_state_dict(ck["model_state_dict"])
        we_sp = embedding_power_spectrum(m_st, p)
        # First param is embed.W_E (d_model, vocab)
        v_we = ck["optimizer_state_dict"]["state"][0]["exp_avg_sq"][:, :p].float().numpy()
        # Mean v_t across d_model per token, then DFT power per frequency
        fft_v = np.abs(np.fft.rfft(v_we - v_we.mean(axis=1, keepdims=True), axis=1)) ** 2
        v_sp = fft_v.mean(axis=0)[1:(p // 2) + 1]
        v_sp = v_sp / (v_sp.sum() + 1e-12)
        ranks_v = v_sp.argsort().argsort() / (len(v_sp) - 1)
        ranks_w = we_sp.argsort().argsort() / (len(we_sp) - 1)
        # Mean v_t power on winning freqs vs non-winning freqs
        win_mask = np.zeros(len(v_sp), dtype=bool)
        for k in fin_freqs:
            win_mask[k - 1] = True
        rows.append(dict(
            parent=par, step=step, n_fin=len(fin_freqs),
            fin_freqs="-".join(map(str, sorted(fin_freqs))),
            vt_pctile_winners=round(float(ranks_v[win_mask].mean()), 4),
            we_pctile_winners=round(float(ranks_w[win_mask].mean()), 4),
            vt_power_winners_mean=round(float(v_sp[win_mask].mean()), 6),
            vt_power_losers_mean=round(float(v_sp[~win_mask].mean()), 6),
            vt_ratio_win_vs_lose=round(float(v_sp[win_mask].mean() / (v_sp[~win_mask].mean() + 1e-12)), 3),
        ))
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"Wrote {out_csv}: mean vt_pctile_winners={np.mean([r['vt_pctile_winners'] for r in rows]):.3f}, mean vt_ratio={np.mean([r['vt_ratio_win_vs_lose'] for r in rows]):.3f}", flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parents", nargs="+", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--step", type=int, default=150)
    ap.add_argument("--K", type=int, default=5000)
    ap.add_argument("--conds", nargs="+", default=["transplant_v_embed", "transplant_v_attn", "transplant_v_mlp", "transplant_v_unembed"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--spectrum-out", default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    if a.threads > 0:
        torch.set_num_threads(a.threads)
    if a.spectrum_out:
        analyze_vt_spectrum(a.parents, a.root, a.step, a.spectrum_out)
    dev = resolve_device(a.device)
    rows = []
    for i, par in enumerate(a.parents):
        donor = a.parents[(i + 1) % len(a.parents)]
        ck = f"{a.root}/{par}/step_{a.step:06d}.pt"
        dck = f"{a.root}/{donor}/step_{a.step:06d}.pt"
        meta = load_checkpoint(ck, map_location="cpu")
        dm = meta["dataset_meta"]
        split = create_fixed_splits(modulus=int(dm["modulus"]), train_fraction=float(dm["train_fraction"]), split_seed=int(dm["split_seed"]))
        ctrl, _ = run_cond(ck, "control", None, a.K, dev, split)
        for c in a.conds:
            _, r = run_cond(ck, c, dck, a.K, dev, split, ctrl)
            rows.append(dict(parent=par, donor=donor, step=a.step, **r))
            print(rows[-1], flush=True)
            with open(a.out, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader(); w.writerows(rows)

if __name__ == "__main__":
    main()
