#!/usr/bin/env python3
"""Minibatch replication of the early-window result (resumable).

Parents: same architecture/optimizer as the main study, but minibatch AdamW (batch=--batch).
Batch order is a pure function of (batch_seed, global_step), so control and branches see
identical future batches without depending on RNG state.

Per (parent, fork step) we run:
  control     alpha=0, same batches
  weight_d0/1 alpha=0.05 tensor-wise, same batches  (as in the main study)
  reshuffle   alpha=0, DIFFERENT future batch order (realistic training-noise perturbation)

Resumability: parent checkpoints, control end-states, and result rows are written to disk
as they complete; rerunning the script skips anything already done. Safe to Ctrl-C anytime.
"""
import argparse, csv, os, time
from pathlib import Path
import torch
from algostab.analysis.fourier_analysis import embedding_power_spectrum, key_frequencies, jaccard
from algostab.data import create_fixed_splits
from algostab.forking.perturbations import apply_weight_perturbation
from algostab.models import build_model
from algostab.stability.functional_stability import compute_functional_agreement
from algostab.training.metrics import evaluate_loss_and_accuracy
from algostab.training.optimizer import build_optimizer_and_scheduler, cross_entropy_high_precision
from algostab.utils.reproducibility import resolve_device, set_seed
import sys; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_fixed_horizon import topk_subspace_dist

CFG = dict(modulus=59, train_fraction=0.8, split_seed=0, n_layers=1, n_heads=4, d_model=128, act_fn="ReLU",
           attn_coeff=0.70, lr=1e-3, weight_decay=2.0, diff_vocab=False, eqn_sign=False)

def batch_idx(n, bs, batch_seed, step):
    g = torch.Generator().manual_seed(batch_seed * 1_000_003 + step)
    return torch.randperm(n, generator=g)[:bs]

def train(model, opt, sch, x, y, start, steps, bs, batch_seed):
    model.train()
    for s in range(start, start + steps):
        i = batch_idx(len(x), bs, batch_seed, s).to(x.device)
        loss = cross_entropy_high_precision(model(x[i])[:, -1, :], y[i])
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()

def atomic_save(obj, path):
    tmp = str(path) + ".tmp"; torch.save(obj, tmp); os.replace(tmp, path)

def load_state(path, dev):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = build_model(CFG, d_vocab=ck["vocab"], n_ctx=ck["n_ctx"]).to(dev); m.load_state_dict(ck["model"])
    opt, sch = build_optimizer_and_scheduler(m, CFG); opt.load_state_dict(ck["opt"]); sch.load_state_dict(ck["sch"])
    for st in opt.state.values():
        for k, v in st.items():
            if torch.is_tensor(v) and k != "step": st[k] = v.to(dev)
    return m, opt, sch

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(501, 513)))
    ap.add_argument("--steps", type=int, nargs="+", default=[25, 50, 100])
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--K", type=int, default=5000)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--out", type=Path, default=Path("outputs/minibatch"))
    a = ap.parse_args()
    dev = resolve_device("auto"); a.out.mkdir(parents=True, exist_ok=True)
    split = create_fixed_splits(modulus=59, train_fraction=0.8, split_seed=0)
    x, y = split.x_train.to(dev), split.y_train.to(dev); xt, yt = split.x_test.to(dev), split.y_test.to(dev)
    res = a.out / "minibatch_fork_timing.csv"
    done = set()
    if res.exists():
        done = {(r["seed"], r["fork_step"], r["cond"]) for r in csv.DictReader(open(res))}
    print(f"device={dev} resuming with {len(done)} completed branches", flush=True)

    for seed in a.seeds:
        pdir = a.out / f"seed{seed}"; pdir.mkdir(exist_ok=True)
        # ---- parent: train to max fork step, saving each fork checkpoint (resumable per checkpoint)
        if not all((pdir / f"step_{s:06d}.pt").exists() for s in a.steps):
            set_seed(seed)
            m = build_model(CFG, d_vocab=split.dataset.vocab, n_ctx=split.dataset.dim).to(dev)
            opt, sch = build_optimizer_and_scheduler(m, CFG); cur = 0
            for s in sorted(a.steps):
                train(m, opt, sch, x, y, cur, s - cur, a.batch, seed); cur = s
                atomic_save(dict(model={k: v.cpu() for k, v in m.state_dict().items()}, opt=opt.state_dict(),
                                 sch=sch.state_dict(), vocab=split.dataset.vocab, n_ctx=split.dataset.dim), pdir / f"step_{s:06d}.pt")
            print(f"[seed{seed}] parent checkpoints saved", flush=True)
        for s in a.steps:
            ck = pdir / f"step_{s:06d}.pt"; cpath = pdir / f"ctrl_end_step{s}.pt"
            # ---- control (cached end state)
            if not cpath.exists():
                m, opt, sch = load_state(ck, dev); t0 = time.time()
                train(m, opt, sch, x, y, s, a.K, a.batch, seed)
                atomic_save({k: v.cpu() for k, v in m.state_dict().items()}, cpath)
                print(f"[seed{seed} s{s}] control done {time.time()-t0:.0f}s", flush=True)
            ctrl = build_model(CFG, d_vocab=split.dataset.vocab, n_ctx=split.dataset.dim)
            ctrl.load_state_dict(torch.load(cpath, map_location="cpu"))
            ctrl_acc = evaluate_loss_and_accuracy(ctrl, split.x_test, split.y_test)[1]
            for cond in ["weight_d0", "weight_d1", "reshuffle"]:
                if (str(seed), str(s), cond) in done: continue
                m, opt, sch = load_state(ck, dev); t0 = time.time()
                if cond.startswith("weight"):
                    apply_weight_perturbation(m, alpha=a.alpha, perturbation_seed=seed * 1000 + s * 10 + int(cond[-1]), mode="tensor_wise")
                bseed = seed if cond.startswith("weight") else seed + 777_777
                train(m, opt, sch, x, y, s, a.K, a.batch, bseed); m = m.cpu()
                f = compute_functional_agreement(m, ctrl, split.dataset.inputs)
                kb, kc = key_frequencies(embedding_power_spectrum(m, 59)), key_frequencies(embedding_power_spectrum(ctrl, 59))
                row = dict(seed=seed, fork_step=s, cond=cond, batch=a.batch, K=a.K,
                           end_val_acc=evaluate_loss_and_accuracy(m, split.x_test, split.y_test)[1], ctrl_val_acc=ctrl_acc,
                           end_S_func=f["functional_agreement"], end_logit_l2=f["mean_logit_l2"],
                           end_subspace_dist=topk_subspace_dist(m, ctrl, 59), end_freq_jaccard=jaccard(kb, kc),
                           end_freqs_branch="-".join(map(str, sorted(kb))), end_freqs_ctrl="-".join(map(str, sorted(kc))),
                           elapsed_s=round(time.time() - t0, 1))
                new = not res.exists()
                with open(res, "a", newline="") as fh:
                    w = csv.DictWriter(fh, fieldnames=list(row)); new and w.writeheader(); w.writerow(row); fh.flush(); os.fsync(fh.fileno())
                print(row, flush=True)
    print("=== ALL DONE ===", flush=True)

if __name__ == "__main__":
    main()
