#!/usr/bin/env python3
"""Publication figures for Stage 1 & Stage 2 (matching story_figures.py style exactly)."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from algostab.analysis.fourier_analysis import embedding_power_spectrum, key_frequencies
from algostab.models import build_model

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
rng = np.random.default_rng(7)


def spec(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = build_model(ck["config"], d_vocab=int(ck["dataset_meta"]["vocab"]), n_ctx=int(ck["dataset_meta"]["n_ctx"]))
    m.load_state_dict(ck["model_state_dict"])
    return embedding_power_spectrum(m, int(ck["dataset_meta"]["modulus"]))


def boot_rate(vals, groups, n_boot=2000):
    df = pd.DataFrame({"v": vals, "g": groups})
    pr = df.groupby("g")["v"].apply(lambda s: (s > 0.1).mean()).values
    b = [rng.choice(pr, len(pr)).mean() for _ in range(n_boot)]
    return pr.mean(), *np.percentile(b, [2.5, 97.5])


def fig_adam_7cond():
    d1 = pd.read_csv(OUT / "stage2_factorial" / "review_adam_matched.csv")
    d2 = pd.read_csv(OUT / "stage2_factorial" / "review_adam_v_isolation.csv")
    d = pd.concat([d1, d2], ignore_index=True)
    d = d[d.cond != "control"]
    order = ["zero_m", "transplant_m", "zero_both", "fresh", "zero_v", "transplant_v", "transplant"]
    labs = [
        "zero $m$\n(keep $v$)",
        "transpl.\n$m$ only",
        "zero\n$m,v$",
        "fresh\nopt.",
        "zero $v$\n(keep $m$)",
        "transpl.\n$v$ only",
        "transpl.\n$m,v$",
    ]
    cols = [GREY, GREY, ORANGE, ORANGE, "#d35400", RED, RED]
    ctrl_ref = {150: 0.0018, 500: 0.0015}

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 3.65), sharey=True)
    for ax, s in zip(axes, [150, 500]):
        for i, c in enumerate(order):
            v = d[(d.step == s) & (d.cond == c)].end_subspace_dist.values
            ax.bar(i, v.mean(), color=cols[i], alpha=0.78, width=0.72)
            ax.scatter(i + rng.uniform(-0.14, 0.14, len(v)), v, c="k", s=13, zorder=3)
        fus = [d[(d.step == s) & (d.cond == c)].first_update_rel.median() / ctrl_ref[s] for c in order]
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([f"{l}\n[{f:.1f}×]" for l, f in zip(labs, fus)], fontsize=7.1)
        ax.set_ylim(-0.008, 0.31)
        ax.axhline(0.1, ls=":", c=RED, lw=0.9)
        ax.text(-0.35, 0.108, "jump (0.10)", fontsize=6.5, color=RED, ha="left")
        ax.set_title(f"{'A' if s == 150 else 'B'}. Fork at step {s}, no weight noise")
        if s == 150:
            ax.set_ylabel("Subspace distance to control ($K=5{,}000$)")
    fig.text(
        0.5, -0.02,
        "[X×]: median first post-fork update size relative to control. Transplanting $v_t$ alone reproduces full $(m,v)$ representation shift at normal update size; $m_t$ alone has negligible effect.",
        ha="center", fontsize=7.8,
    )
    fig.tight_layout()
    fig.savefig(FIG / "story_fig6_optimizer.png", bbox_inches="tight")
    plt.close(fig)
    print("Saved story_fig6_optimizer.png")


def fig_competition_3panel():
    parents = sorted((OUT / "scale40" / "checkpoints").glob("parent_*"))
    steps = [0, 25, 50, 100]
    ov = {s: [] for s in steps}
    nulls = []
    for p in parents:
        fin = key_frequencies(spec(p / "step_020000.pt"))
        nulls.append(len(fin) / 29)
        for s in steps:
            sp = spec(p / f"step_{s:06d}.pt")
            top = set(np.argsort(sp)[::-1][:len(fin)] + 1)
            ov[s].append(len(top & fin) / len(fin))
    Pm = pd.read_csv(OUT / "scale40" / "persist_k5000.csv")
    g = Pm[Pm.end_freq_jaccard < 1]
    ranks = []
    for _, r in g.iterrows():
        sp = spec(OUT / f"scale40/checkpoints/{r.parent_id}/step_{int(r.fork_step):06d}.pt")
        order = list(np.argsort(sp)[::-1] + 1)
        ranks += [
            order.index(f) + 1
            for f in set(map(int, r.end_freqs_branch.split("-"))) - set(map(int, r.end_freqs_ctrl.split("-")))
        ]
    iv = pd.read_csv(OUT / "scale40" / "review_init_intervene.csv")

    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.4))
    ax = axes[0]
    mu = [np.mean(ov[s]) for s in steps]
    ci = [np.percentile([rng.choice(ov[s], 40).mean() for _ in range(2000)], [2.5, 97.5]) for s in steps]
    ax.errorbar(
        range(4), mu,
        yerr=np.array([[m - c[0], c[1] - m] for m, c in zip(mu, ci)]).T,
        fmt="o-", c=RED, capsize=3, label="observed",
    )
    ax.axhline(np.mean(nulls), ls="--", c=GREY, label="chance")
    ax.set_xticks(range(4))
    ax.set_xticklabels(["0 (init)", 25, 50, 100])
    ax.set_ylim(0, 1)
    ax.set_xlabel("Training step")
    ax.set_ylabel("Overlap of top-$|K|$ frequencies\nwith final key set")
    ax.legend(frameon=False, fontsize=7.5)
    ax.set_title("A. Favored from initialization")

    ax = axes[1]
    ax.hist(ranks, bins=np.arange(0.5, 30.5, 1), color=RED, alpha=0.85)
    ax.axvspan(0.5, 8.5, color="#fdecea", zorder=0)
    ax.set_xlabel("Fork-point power rank of recruited freq.")
    ax.set_ylabel("Count")
    ax.set_title(f"B. Runner-ups promoted ({np.mean(np.array(ranks) <= 8):.0%} in top 8)")

    ax = axes[2]
    gammas = [1.0, 2.0, 3.0]
    won = [iv[iv.gamma == gm].target_won.mean() for gm in gammas]
    vacc = [iv[iv.gamma == gm].val_acc.median() for gm in gammas]
    x = np.arange(3)
    ax.bar(x - 0.18, won, 0.36, color=RED, alpha=0.85, label="target freq. wins")
    ax.bar(x + 0.18, vacc, 0.36, color=BLUE, alpha=0.82, label="median val. acc ($K=5$k)")
    for i, (w, va) in enumerate(zip(won, vacc)):
        ax.text(i - 0.18, w + 0.025, f"{int(round(w * 12))}/12", ha="center", fontsize=7, color=RED, fontweight="bold")
        ax.text(i + 0.18, va + 0.025, f"{100 * va:.0f}%", ha="center", fontsize=7, color=BLUE)
    ax.set_xticks(x)
    ax.set_xticklabels([r"$\gamma=1.0$" + "\n(ctrl)", r"$\gamma=2.0$", r"$\gamma=3.0$"])
    ax.set_ylim(0, 1.28)
    ax.set_ylabel("Fraction")
    ax.legend(frameon=False, fontsize=6.8, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.01))
    ax.set_title("C. Step-0 boost (12 parents)")

    fig.tight_layout()
    fig.savefig(FIG / "story_fig4_competition.png", bbox_inches="tight")
    plt.close(fig)
    print("Saved story_fig4_competition.png")


def fig_dense_window():
    d = pd.read_csv(OUT / "dense_window" / "dense_window_k5000.csv")
    steps = sorted(d.fork_step.unique())
    parents = sorted(d.parent.unique())

    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.55), gridspec_kw={"width_ratios": [1.15, 1.05, 1.15]})

    # Panel A: Jump fraction vs fork step
    ax = axes[0]
    rates, lo, hi, v_acc = [], [], [], []
    for s in steps:
        sub = d[d.fork_step == s]
        r, l, h = boot_rate(sub.end_subspace_dist.values, sub.parent.values)
        rates.append(r); lo.append(r - l); hi.append(h - r)
        v_acc.append(sub.fork_val_acc.mean())
    ax.errorbar(steps, rates, yerr=[lo, hi], fmt="o-", c=RED, capsize=2.8, lw=1.6, label="jump rate (95% CI)")
    ax.axvspan(10, 25, color="#fdecea", zorder=0, label="plateau (10–25)")
    ax.set_xlabel("Fork step $t$")
    ax.set_ylabel("Fraction of branches jumping (>0.10)")
    ax.set_ylim(-0.03, 0.62)
    ax.set_xlim(5, 156)
    ax2 = ax.twinx()
    ax2.plot(steps, v_acc, "--", c=BLUE, lw=1.2, alpha=0.85, label="mean val. acc at fork")
    ax2.spines["top"].set_visible(False)
    ax2.set_ylabel("Mean val. acc at fork", color=BLUE, fontsize=8)
    ax2.tick_params(axis="y", labelcolor=BLUE, labelsize=7.5)
    ax2.set_ylim(-0.04, 1.08)
    lines1, labs1 = ax.get_legend_handles_labels()
    lines2, labs2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labs1 + labs2, fontsize=6.7, frameon=False, loc="upper right")
    ax.set_title(f"A. Plateau to cliff ({len(parents)} parents, $K=5$k)")

    # Panel B: Jump fraction vs fork_train_acc bin
    ax = axes[1]
    bins = [(0, 0.05, "0–5%"), (0.05, 0.15, "5–15%"), (0.15, 0.35, "15–35%"), (0.35, 0.65, "35–65%"), (0.65, 0.95, "65–95%"), (0.95, 1.01, "95–100%")]
    xs, brates, blo, bhi, ns = [], [], [], [], []
    for i, (b0, b1, blab) in enumerate(bins):
        sub = d[(d.fork_train_acc >= b0) & (d.fork_train_acc < b1)]
        if len(sub) == 0:
            continue
        r, l, h = boot_rate(sub.end_subspace_dist.values, sub.parent.values)
        xs.append(i); brates.append(r); blo.append(r - l); bhi.append(h - r); ns.append(len(sub))
    ax.bar(xs, brates, color=RED, alpha=0.78, width=0.68)
    ax.errorbar(xs, brates, yerr=[blo, bhi], fmt="none", ecolor="k", elinewidth=0.9, capsize=2.5)
    for x0, r, h, n in zip(xs, brates, bhi, ns):
        ax.text(x0, r + h + 0.025, f"n={n}", ha="center", fontsize=6.5, color="#444")
    ax.set_xticks(range(len(bins)))
    ax.set_xticklabels([b[2] for b in bins], fontsize=7.2, rotation=18)
    ax.set_ylim(0, 0.62)
    ax.set_xlabel("Training accuracy at fork $t$")
    ax.set_ylabel("Fraction of branches jumping (>0.10)")
    ax.set_title("B. Window closes before 65% train acc")

    # Panel C: Per-parent heatmap (mean subspace_dist)
    ax = axes[2]
    mat = np.zeros((len(parents), len(steps)))
    for i, p in enumerate(parents):
        for j, s in enumerate(steps):
            sub = d[(d.parent == p) & (d.fork_step == s)]
            mat[i, j] = sub.end_subspace_dist.max() if len(sub) else np.nan
    im = ax.imshow(mat, aspect="auto", cmap="Reds", vmin=0, vmax=0.45)
    ax.set_xticks(range(len(steps)))
    ax.set_xticklabels(steps, fontsize=7.0, rotation=35)
    ax.set_yticks(range(len(parents)))
    ax.set_yticklabels([p.split("_")[-1] for p in parents], fontsize=7.2)
    ax.set_xlabel("Fork step $t$")
    ax.set_title("C. Max subspace dist. per parent")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.ax.tick_params(labelsize=7)

    fig.tight_layout()
    fig.savefig(FIG / "story_fig7_dense_window.png", bbox_inches="tight")
    plt.close(fig)
    print("Saved story_fig7_dense_window.png")


if __name__ == "__main__":
    import sys
    targets = sys.argv[1:] if len(sys.argv) > 1 else ["adam", "comp", "dense"]
    if "adam" in targets:
        fig_adam_7cond()
    if "comp" in targets:
        fig_competition_3panel()
    if "dense" in targets:
        fig_dense_window()
