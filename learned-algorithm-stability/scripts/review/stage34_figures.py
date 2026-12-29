#!/usr/bin/env python3
"""Publication figures for 2-layer Transformer, N=10/layer-wise Adam v_t, and modular multiplication.
Matches story_figures.py styling exactly (220 DPI, same palette/fonts/spines)."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parents[3]
OUT = BASE / "learned-algorithm-stability" / "outputs"
FIG = BASE / "paper" / "figures"

RED, BLUE, GREY, GREEN, ORANGE = "#c0392b", "#4a6fa5", "#8c8c8c", "#2e8b57", "#e08e0b"
plt.rcParams.update({
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 220,
})
rng = np.random.default_rng(11)


def boot_rate(vals, groups, n_boot=2000):
    df = pd.DataFrame({"v": vals, "g": groups})
    pr = df.groupby("g")["v"].apply(lambda s: (s > 0.1).mean()).values
    b = [rng.choice(pr, len(pr)).mean() for _ in range(n_boot)]
    return pr.mean(), *np.percentile(b, [2.5, 97.5])


def fig_vt_mechanism():
    """3-panel figure: (A) N=10 v_t vs m_t isolation, (B) Layer-wise v_t transplant, (C) W_E v_t 2k harmonic."""
    r1 = pd.read_csv(OUT / "stage2_factorial" / "review_adam_v_isolation.csv")
    r1 = r1[(r1.step == 150) & (r1.cond.isin(["transplant_v", "transplant_m"]))]
    r2 = pd.read_csv(OUT / "stage2_factorial" / "review_adam_v_iso_scale5.csv")
    iso = pd.concat([r1[["parent", "cond", "end_subspace_dist", "first_update_rel"]],
                     r2[["parent", "cond", "end_subspace_dist", "first_update_rel"]]], ignore_index=True)

    lw = pd.read_csv(OUT / "stage2_factorial" / "review_vt_layerwise_conf5.csv")
    sp = pd.read_csv(OUT / "stage2_factorial" / "review_vt_spectrum_scale40.csv")

    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.55), gridspec_kw={"width_ratios": [1.0, 1.2, 1.05]})

    # Panel A: N=10 paired v_t vs m_t
    ax = axes[0]
    parents = sorted(iso.parent.unique())
    vs = [iso[(iso.parent == p) & (iso.cond == "transplant_v")].end_subspace_dist.iloc[0] for p in parents]
    ms = [iso[(iso.parent == p) & (iso.cond == "transplant_m")].end_subspace_dist.iloc[0] for p in parents]
    for m, v in zip(ms, vs):
        ax.plot([0, 1], [m, v], c="#999", lw=0.8, alpha=0.8)
    ax.scatter(np.zeros(len(ms)), ms, c=GREY, s=26, zorder=3)
    ax.scatter(np.ones(len(vs)), vs, c=RED, s=26, zorder=3)
    ax.axhline(0.1, ls=":", c=RED, lw=0.8)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["transpl. $m_t$\n[1st 1.7×]", "transpl. $v_t$\n[1st 1.3×]"], fontsize=8)
    ax.set_xlim(-0.35, 1.35)
    ax.set_ylim(-0.01, 0.255)
    ax.set_ylabel("Subspace distance to control ($K=5$k)")
    ax.set_title("A. $v_t$ vs. $m_t$ ($N=10$, $p=1.95\\times10^{-3}$)")

    # Panel B: Layer-wise v_t transplant
    ax = axes[1]
    order = ["transplant_v_embed", "transplant_v_attn", "transplant_v_mlp", "transplant_v_unembed"]
    labs = ["embed\nonly", "attn\nonly", "MLP\nonly", "unembed\nonly"]
    cols = [RED, ORANGE, GREY, GREY]
    for i, (c, col) in enumerate(zip(order, cols)):
        vals = lw[lw.cond == c].end_subspace_dist.values
        ax.bar(i, np.median(vals), color=col, alpha=0.78, width=0.66)
        ax.scatter(i + rng.uniform(-0.14, 0.14, len(vals)), vals, c="k", s=16, zorder=3)
    ax.axhline(0.1, ls=":", c=RED, lw=0.8)
    ax.set_xticks(range(4))
    ax.set_xticklabels(labs, fontsize=8)
    ax.set_ylim(-0.005, 0.195)
    ax.set_ylabel("Subspace distance (bar = median)")
    ax.set_title("B. Layer-wise $v_t$ transplant ($N=5$)")

    # Panel C: W_E v_t doubled-harmonic spectrum (N=40)
    ax = axes[2]
    # Recompute exact 2k percentiles from saved checkpoints for accuracy
    import torch
    from algostab.forking.state_restore import load_checkpoint
    from algostab.models import build_model
    from algostab.analysis.fourier_analysis import embedding_power_spectrum, key_frequencies
    p = 59
    nf = p // 2
    fold = lambda x: min(x % p, p - (x % p))
    pct_k, pct_2k = [], []
    for pdir in sorted((OUT / "scale40" / "checkpoints").glob("parent_*")):
        ck = load_checkpoint(pdir / "step_000150.pt", map_location="cpu")
        ckf = load_checkpoint(pdir / "step_020000.pt", map_location="cpu")
        mf = build_model(ckf["config"], d_vocab=int(ckf["dataset_meta"]["vocab"]), n_ctx=int(ckf["dataset_meta"]["n_ctx"]))
        mf.load_state_dict(ckf["model_state_dict"])
        fin = key_frequencies(embedding_power_spectrum(mf, p))
        v = ck["optimizer_state_dict"]["state"][0]["exp_avg_sq"][:, :p].float().numpy()
        fv = (np.abs(np.fft.rfft(v - v.mean(1, keepdims=True), axis=1)) ** 2).mean(0)[1:nf + 1]
        rk = fv.argsort().argsort() / (nf - 1)
        pct_k.append(np.mean([rk[k - 1] for k in fin]))
        pct_2k.append(np.mean([rk[fold(2 * k) - 1] for k in fin]))
    for i, (vals, col, lab) in enumerate([(pct_k, BLUE, "at $k$"), (pct_2k, RED, "at $2k$ mod $p$")]):
        ax.bar(i, np.mean(vals), color=col, alpha=0.78, width=0.58)
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(vals)), vals, c="k", s=10, alpha=0.65, zorder=3)
    ax.axhline(0.5, ls="--", c=GREY, lw=0.9, label="chance (0.50)")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["winning\nfreq. $k$", "doubled\n$2k$ mod $p$"], fontsize=8)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Mean percentile rank in $\\mathrm{DFT}(v_t)$")
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    ax.set_title("C. $2k$ mod $p$ in $\\mathrm{DFT}(v_t)$ ($N=40$)")

    fig.tight_layout()
    fig.savefig(FIG / "story_fig8_vt_mechanism.png", bbox_inches="tight")
    plt.close(fig)
    print("Saved story_fig8_vt_mechanism.png")


def fig_generality_depth_task():
    """2-panel figure: (A) 2-layer vs 1-layer dense window vs fork step, (B) ModMul vs ModAdd window."""
    d1 = pd.read_csv(OUT / "dense_window" / "dense_window_k5000.csv")
    d2 = pd.read_csv(OUT / "twolayer" / "twolayer_all_80.csv")
    mm_files = sorted((OUT / "modmul").glob("modmul_seed*.csv"))
    mm = pd.concat([pd.read_csv(f) for f in mm_files], ignore_index=True)

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.6))

    # Panel A: Jump rate vs fork step (1-layer dense, 2-layer, modmul)
    ax = axes[0]
    for df, col, lab, ls in [
        (d1, BLUE, "1-layer mod add ($N=10$)", "o-"),
        (d2, RED, "2-layer mod add ($N=8$)", "s-"),
        (mm, GREEN, "1-layer mod mul ($N=6$)", "^-"),
    ]:
        steps = sorted(df.fork_step.unique())
        rates, lo, hi = [], [], []
        for s in steps:
            sub = df[df.fork_step == s]
            r, l, h = boot_rate(sub.end_subspace_dist.values, sub.parent.values)
            rates.append(r); lo.append(r - l); hi.append(h - r)
        ax.errorbar(steps, rates, yerr=[lo, hi], fmt=ls, c=col, capsize=2.5, lw=1.5, label=lab)
    ax.set_xlabel("Fork step $t$")
    ax.set_ylabel("Fraction of branches jumping (>0.10)")
    ax.set_ylim(-0.04, 1.06)
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")
    ax.set_title("A. Across depth and task (vs. fork step)")

    # Panel B: Same three settings indexed by fork-point training accuracy
    ax = axes[1]
    bins = [(0, 0.05, "0–5%"), (0.05, 0.15, "5–15%"), (0.15, 0.50, "15–50%"), (0.50, 0.95, "50–95%"), (0.95, 1.01, "95–100%")]
    for df, col, lab, ls, off in [
        (d1, BLUE, "1-layer mod add", "o-", -0.10),
        (d2, RED, "2-layer mod add", "s-", 0.0),
        (mm, GREEN, "1-layer mod mul", "^-", 0.10),
    ]:
        xs, ys = [], []
        for i, (b0, b1, _) in enumerate(bins):
            sub = df[(df.fork_train_acc >= b0) & (df.fork_train_acc < b1)]
            if len(sub) < 4:
                continue
            xs.append(i + off)
            ys.append((sub.end_subspace_dist > 0.1).mean())
        ax.plot(xs, ys, ls, c=col, lw=1.5, markersize=5.5, label=lab)
    ax.set_xticks(range(len(bins)))
    ax.set_xticklabels([b[2] for b in bins], fontsize=8)
    ax.set_ylim(-0.04, 1.06)
    ax.set_xlabel("Training accuracy at fork $t$")
    ax.set_ylabel("Pooled jump fraction (>0.10)")
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")
    ax.set_title("B. Indexed by training-set fitting progress")

    fig.tight_layout()
    fig.savefig(FIG / "story_fig9_depth_task.png", bbox_inches="tight")
    plt.close(fig)
    print("Saved story_fig9_depth_task.png")


if __name__ == "__main__":
    import sys
    targets = sys.argv[1:] if len(sys.argv) > 1 else ["vt", "gen"]
    if "vt" in targets:
        fig_vt_mechanism()
    if "gen" in targets:
        fig_generality_depth_task()
