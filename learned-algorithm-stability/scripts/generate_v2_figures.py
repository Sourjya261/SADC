#!/usr/bin/env python3
"""Generate clean main-text figures for the revised paper."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

BASE = Path("/Users/sourjya/Projects/stability_research")
OUT = BASE / "learned-algorithm-stability" / "outputs"
FIG = BASE / "paper" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "figure.dpi": 220,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def make_fig2_early_window() -> None:
    f40 = pd.read_csv(OUT / "scale40" / "fork_timing.csv")
    p5 = pd.read_csv(OUT / "scale40" / "persist_k5000.csv")
    ab = pd.read_csv(OUT / "scale40" / "ablation.csv")
    m = p5.merge(f40, on=["parent_id", "fork_step", "direction"], suffixes=("_5k", "_2k"))

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8))
    steps = [25, 50, 75, 100]
    rng = np.random.default_rng(42)

    # Panel A: 40-parent subspace dist by step
    ax = axes[0]
    for i, s in enumerate(steps):
        vals = f40.loc[f40["fork_step"] == s, "end_subspace_dist"].to_numpy()
        jit = rng.uniform(-0.18, 0.18, size=len(vals))
        colors = np.where(vals > 0.1, "#c0392b", "#4a6fa5")
        ax.scatter(np.full_like(vals, i, dtype=float) + jit, vals, c=colors, s=16, alpha=0.65, edgecolors="none")
        q25, q50, q75 = np.percentile(vals, [25, 50, 75])
        ax.plot([i - 0.25, i + 0.25], [q50, q50], color="black", lw=2.0, zorder=4)
        ax.plot([i, i], [q25, q75], color="black", lw=1.4, zorder=4)
        rate = 100.0 * np.mean(vals > 0.1)
        ax.text(i, float(np.max(vals)) + 0.016, f"{rate:.1f}%", ha="center", va="bottom", fontsize=8, color="#c0392b", fontweight="bold")
    ax.axhline(0.25, color="#7f8c8d", ls="--", lw=1.0, label="1-freq swap (2/8 = 0.25)")
    ax.axhline(0.10, color="#c0392b", ls=":", lw=0.9, alpha=0.7, label="Jump threshold (0.10)")
    ax.set_xticks(range(len(steps)))
    ax.set_xticklabels([str(s) for s in steps])
    ax.set_xlabel("Fork step $t$")
    ax.set_ylabel("Subspace distance ($K=2{,}000$)")
    ax.set_ylim(-0.015, 0.485)
    ax.set_title("A. Early window across 40 parents")
    ax.legend(loc="upper right", frameon=True, framealpha=0.9)

    # Panel B: Frequency-flip rate & K=5000 persistence
    ax = axes[1]
    flip_rates = [100.0 * np.mean(f40.loc[f40["fork_step"] == s, "end_freq_jaccard"] < 1.0) for s in steps]
    bars = ax.bar(range(len(steps)), flip_rates, width=0.52, color="#2c7fb8", alpha=0.88)
    for bar, r in zip(bars, flip_rates):
        ax.text(bar.get_x() + bar.get_width() / 2, r + 1.0, f"{r:.1f}%", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(range(len(steps)))
    ax.set_xticklabels([str(s) for s in steps])
    ax.set_xlabel("Fork step $t$")
    ax.set_ylabel("Key-frequency set changed (%)")
    ax.set_ylim(0, 46)
    ax.set_title("B. Frequency-set switching & $K=5{,}000$ persistence")

    # Inset text box for K=5000 persistence
    j_persist = 100.0 * np.mean(m.loc[m["end_freq_jaccard_2k"] < 1.0, "end_freq_jaccard_5k"] < 1.0)
    s_persist = 100.0 * np.mean(m.loc[m["end_subspace_dist_2k"] > 0.1, "end_subspace_dist_5k"] > 0.1)
    ax.text(
        0.96, 0.93,
        f"$K=5{{,}}000$ rerun ($n=88$):\n"
        f"• Freq flips persist: {j_persist:.1f}% (28/54)\n"
        f"• Jumps persist: {s_persist:.1f}% (33/44)",
        transform=ax.transAxes, ha="right", va="top", fontsize=8,
        bbox=dict(boxstyle="round,pad=0.35", fc="#f7f9fb", ec="#b0bec5")
    )

    # Panel C: Causal double dissociation on 8 swap cases
    ax = axes[2]
    sw = ab[ab["type"] == "swap"]
    br_only = sw[sw["freq_set_only_in"] == "branch"]
    ct_only = sw[sw["freq_set_only_in"] == "ctrl"]
    x = np.array([0, 1])
    w = 0.32
    br_means = [br_only["branch_acc_drop"].mean() * 100, ct_only["branch_acc_drop"].mean() * 100]
    ct_means = [br_only["ctrl_acc_drop"].mean() * 100, ct_only["ctrl_acc_drop"].mean() * 100]
    ax.bar(x - w / 2, br_means, width=w, color="#d95f02", alpha=0.85, label="Branch acc drop")
    ax.bar(x + w / 2, ct_means, width=w, color="#1b9e77", alpha=0.85, label="Control acc drop")
    # Overlay individual points
    ax.scatter(np.zeros(len(br_only)) - w / 2 + rng.uniform(-0.04, 0.04, len(br_only)),
               br_only["branch_acc_drop"] * 100, color="#7f2704", s=20, zorder=5)
    ax.scatter(np.ones(len(ct_only)) + w / 2 + rng.uniform(-0.04, 0.04, len(ct_only)),
               ct_only["ctrl_acc_drop"] * 100, color="#00441b", s=20, zorder=5)
    ax.set_xticks(x)
    ax.set_xticklabels(["Ablate branch-only\nfrequency ($n=7$)", "Ablate control-only\nfrequency ($n=8$)"])
    ax.set_ylabel("Accuracy drop upon ablation (%)")
    ax.set_ylim(-2, 66)
    ax.set_title("C. Causal double dissociation (8 swaps)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.9)

    fig.tight_layout()
    fig.savefig(FIG / "fig2_early_window_and_switching.png", bbox_inches="tight")
    plt.close(fig)


def make_fig3_predictor_and_dose() -> None:
    import torch
    from algostab.analysis.fourier_analysis import compute_embedding_fourier_metrics
    from algostab.models import build_model

    f40 = pd.read_csv(OUT / "scale40" / "fork_timing.csv")
    d50 = f40[f40["fork_step"] == 50].groupby("parent_id")["end_subspace_dist"].mean()
    rows = []
    for pid, target in d50.items():
        ck = torch.load(OUT / "scale40" / "checkpoints" / pid / "step_000050.pt", map_location="cpu", weights_only=False)
        m = build_model(ck["config"], d_vocab=int(ck["dataset_meta"]["vocab"]), n_ctx=int(ck["dataset_meta"]["n_ctx"]))
        m.load_state_dict(ck["model_state_dict"])
        met = compute_embedding_fourier_metrics(m, int(ck["dataset_meta"]["modulus"]))
        rows.append({"parent_id": pid, "fourier_topk": met["fourier_topk_ratio"], "mean_sub": float(target)})
    pdf = pd.DataFrame(rows)
    rho = spearmanr(pdf["fourier_topk"], pdf["mean_sub"]).statistic

    dr = pd.read_csv(OUT / "scale40" / "dose_response_step25.csv")
    p5 = pd.read_csv(OUT / "scale40" / "persist_k5000.csv")
    parents10 = sorted(dr["parent_id"].unique())
    p05 = p5[(p5["fork_step"] == 25) & (p5["parent_id"].isin(parents10))]
    all_dr = pd.concat([dr, p05], ignore_index=True)

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8))

    # Panel A: Step-50 predictor (log y-axis so low-sensitivity parents aren't squashed)
    ax = axes[0]
    colors = np.where(pdf["mean_sub"] > 0.1, "#c0392b", "#4a6fa5")
    ax.scatter(pdf["fourier_topk"], pdf["mean_sub"], c=colors, s=34, alpha=0.85, edgecolors="white", lw=0.5)
    z = np.polyfit(pdf["fourier_topk"], np.log10(pdf["mean_sub"]), 1)
    xs = np.linspace(pdf["fourier_topk"].min(), pdf["fourier_topk"].max(), 50)
    ax.plot(xs, 10 ** np.polyval(z, xs), color="#2c3e50", ls="--", lw=1.2)
    ax.set_yscale("log")
    ax.set_ylim(1.2e-3, 0.6)
    ax.set_xlabel("Step-50 embedding Fourier concentration (top-5 ratio)")
    ax.set_ylabel("Mean step-50 subspace distance (log scale)")
    ax.set_title("A. Fork-point predictor across 40 parents")
    ax.text(
        0.96, 0.94,
        f"Raw Spearman $\\rho = {rho:+.3f}$\n"
        f"5-fold CV $\\rho = +0.387$\n"
        f"Perm $p = 0.0066$ (Bonf. $p = 0.033$)\n"
        f"Partial $\\rho$ | val acc@100 $= -0.24$ ($p=0.14$)",
        transform=ax.transAxes, ha="right", va="top", fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.35", fc="#f7f9fb", ec="#b0bec5")
    )

    # Panel B: jump rate vs alpha, selected vs unselected parents (parent-cluster bootstrap CIs)
    ax = axes[1]
    ub = pd.read_csv(OUT / "scale40" / "review_dose_unbiased.csv")
    def curve(df):
        out = []
        for a in sorted(df["alpha"].unique()):
            g = df[df["alpha"] == a]; pr = g.groupby("parent_id")["end_subspace_dist"].apply(lambda v: (v > 0.1).mean())
            bs = [rng.choice(pr.values, len(pr)).mean() for _ in range(2000)]
            out.append((a, pr.mean(), *np.percentile(bs, [2.5, 97.5]), int((g["end_subspace_dist"] > 0.1).sum()), len(g)))
        return np.array(out)
    rng = np.random.default_rng(7)
    for df, lab, col in [(all_dr, "10 selected switchers", "#c0392b"), (ub, "10 unselected parents", "#4a6fa5")]:
        c = curve(df)
        ax.errorbar(c[:, 0], c[:, 1], yerr=[c[:, 1] - c[:, 2], c[:, 3] - c[:, 1]], marker="o", color=col, capsize=3, lw=1.5, label=lab)
        for a, r, _, _, k, n in c:
            ax.annotate(f"{int(k)}/{int(n)}", (a, r), textcoords="offset points", xytext=(6, -10 if col == "#4a6fa5" else 6), fontsize=7.5, color=col)
    ax.set_xscale("log"); ax.set_ylim(-0.03, 1.0)
    ax.set_xlabel(r"Equal-per-tensor perturbation $\alpha$ (step 25, $K=5{,}000$)")
    ax.set_ylabel(r"Fraction of branches with subspace dist $> 0.10$")
    ax.set_title("B. Dose--response: selection inflates the rate")
    ax.legend(fontsize=8, loc="upper left", frameon=False)

    fig.tight_layout()
    fig.savefig(FIG / "fig3_predictor_and_dose_response.png", bbox_inches="tight")
    plt.close(fig)


def make_fig5_mod53() -> None:
    f40 = pd.read_csv(OUT / "scale40" / "fork_timing.csv")
    m53 = pd.read_csv(OUT / "mod53" / "fork_timing_k5000.csv")

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6))
    steps = [25, 50, 100]
    x = np.arange(len(steps))
    w = 0.34

    # Panel A: Jump rate > 0.1
    r59 = [100.0 * np.mean(f40.loc[f40["fork_step"] == s, "end_subspace_dist"] > 0.1) for s in steps]
    r53 = [100.0 * np.mean(m53.loc[m53["fork_step"] == s, "end_subspace_dist"] > 0.1) for s in steps]
    ax = axes[0]
    b1 = ax.bar(x - w / 2, r59, width=w, color="#4a6fa5", label="$p=59$ ($N=40$, $K=2{,}000$)")
    b2 = ax.bar(x + w / 2, r53, width=w, color="#e67e22", label="$p=53$ ($N=12$, $K=5{,}000$)")
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([str(s) for s in steps])
    ax.set_xlabel("Fork step $t$")
    ax.set_ylabel("Branches jumping (subspace dist > 0.10, %)")
    ax.set_ylim(0, 35)
    ax.set_title("A. Early window replicates at $p=53$")
    ax.legend(frameon=True, framealpha=0.9)

    # Panel B: Median subspace dist
    med59 = [f40.loc[f40["fork_step"] == s, "end_subspace_dist"].median() for s in steps]
    med53 = [m53.loc[m53["fork_step"] == s, "end_subspace_dist"].median() for s in steps]
    ax = axes[1]
    ax.plot(x, med59, "o-", color="#4a6fa5", lw=2.0, label="$p=59$ median")
    ax.plot(x, med53, "s--", color="#e67e22", lw=2.0, label="$p=53$ median")
    ax.set_xticks(x)
    ax.set_xticklabels([str(s) for s in steps])
    ax.set_xlabel("Fork step $t$")
    ax.set_ylabel("Median subspace distance")
    ax.set_ylim(0, 0.018)
    ax.set_title("B. Median subspace decay across moduli")
    ax.legend(frameon=True, framealpha=0.9)

    fig.tight_layout()
    fig.savefig(FIG / "fig5_mod53_generality.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_fig2_early_window()
    make_fig3_predictor_and_dose()
    make_fig5_mod53()
    print("Generated 3 figures in", FIG)
