#!/usr/bin/env python3
"""Generate 3-panel fixed-horizon (K=5000) figure with per-branch points, normalized logits, and tensor-wise control."""
from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    fh = pd.read_csv(root / "outputs" / "fixed_horizon" / "fixed_horizon_all_120.csv")
    tw = pd.read_csv(root / "outputs" / "fixed_horizon" / "tensor_wise_48.csv")

    # Parent logit L2 norms measured at steps 50, 150, 500, 5000, 20000 (confirmatory parents)
    t0_norm = {50: 4.661, 150: 44.057, 500: 69.308, 5000: 120.261}
    end_norm = {50: 120.261, 150: 120.261, 500: 120.261, 5000: 119.077}

    for df_x in (fh, tw):
        df_x["t0_norm_logit"] = df_x["t0_logit_l2"] / df_x["fork_step"].map(t0_norm)
        df_x["end_norm_logit"] = df_x["end_logit_l2"] / df_x["fork_step"].map(end_norm)

    steps = [50, 150, 500, 5000]
    x = np.arange(len(steps))
    step_labels = ["50", "150", "500", "5,000"]
    rng = np.random.default_rng(7)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.0), dpi=300)

    # Panel A: Per-branch end_subspace_dist (Global N=120 vs Tensor-wise N=48)
    ax = axes[0]
    for idx_s, s in enumerate(steps):
        sub_g = fh[fh["fork_step"] == s]["end_subspace_dist"].clip(lower=2e-5).to_numpy()
        sub_t = tw[tw["fork_step"] == s]["end_subspace_dist"].clip(lower=2e-5).to_numpy()
        jg = rng.uniform(-0.18, -0.04, size=len(sub_g))
        jt = rng.uniform(0.04, 0.18, size=len(sub_t))
        ax.scatter(idx_s + jg, sub_g, s=16, alpha=0.55, color="#1f77b4", label="Global-norm (N=120)" if idx_s == 0 else "")
        ax.scatter(idx_s + jt, sub_t, s=22, alpha=0.75, marker="^", color="#d62728", label="Equal-per-tensor (N=48)" if idx_s == 0 else "")
        ax.plot([idx_s - 0.22, idx_s - 0.02], [np.median(sub_g)] * 2, color="black", lw=2.0)
        ax.plot([idx_s + 0.02, idx_s + 0.22], [np.median(sub_t)] * 2, color="#7a0000", lw=2.0)
    ax.axhline(0.00066, color="#444444", linestyle="--", lw=1.1, label="Within-run noise (0.00066)")
    ax.set_yscale("log")
    ax.set_ylim(1.5e-5, 0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(step_labels)
    ax.set_xlabel("Fork step $t$")
    ax.set_ylabel("Final subspace distance ($t+5{,}000$)")
    ax.set_title("A. Per-branch subspace divergence", fontweight="bold", loc="left")
    ax.grid(True, which="major", alpha=0.25, linestyle=":")
    ax.legend(frameon=False, fontsize=7.5, loc="lower left")

    # Panel B: Normalized logit L2 (t+0 vs t+5000, Global N=120)
    ax = axes[1]
    t0_med = [fh[fh["fork_step"] == s]["t0_norm_logit"].median() for s in steps]
    end_med = [fh[fh["fork_step"] == s]["end_norm_logit"].median() for s in steps]
    t0_iqr = [np.percentile(fh[fh["fork_step"] == s]["t0_norm_logit"], [25, 75]) for s in steps]
    end_iqr = [np.percentile(fh[fh["fork_step"] == s]["end_norm_logit"], [25, 75]) for s in steps]
    ax.errorbar(
        x - 0.08, t0_med,
        yerr=[np.array([m - q[0] for m, q in zip(t0_med, t0_iqr)]), np.array([q[1] - m for m, q in zip(t0_med, t0_iqr)])],
        marker="s", linestyle="--", color="#ff7f0e", lw=1.8, capsize=3, label="Immediate $t+0$ (median/IQR)",
    )
    ax.errorbar(
        x + 0.08, end_med,
        yerr=[np.array([m - q[0] for m, q in zip(end_med, end_iqr)]), np.array([q[1] - m for m, q in zip(end_med, end_iqr)])],
        marker="o", linestyle="-", color="#1f77b4", lw=1.8, capsize=3, label="Final $t+5{,}000$ (median/IQR)",
    )
    ax.axhline(0.01899, color="#444444", linestyle="--", lw=1.1, label="Within-run noise (0.019)")
    ax.set_yscale("log")
    ax.set_ylim(0.001, 0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(step_labels)
    ax.set_xlabel("Fork step $t$")
    ax.set_ylabel(r"Normalized logit $L_2$ / $\|\mathrm{logits}_{\mathrm{parent}}\|_2$")
    ax.set_title("B. Scale-normalized logit response", fontweight="bold", loc="left")
    ax.grid(True, which="major", alpha=0.25, linestyle=":")
    ax.legend(frameon=False, fontsize=7.5, loc="lower left")

    # Panel C: Step-50 jump rate by parent_id across FH_120 & TW_48
    ax = axes[2]
    parents = ["seed101", "seed102", "seed103", "seed104", "seed105"]
    fh50 = fh[fh["fork_step"] == 50]
    tw50 = tw[tw["fork_step"] == 50]
    xp = np.arange(len(parents))
    for i, p in enumerate(parents):
        pid = f"parent_00{i+1}_{p}"
        vals_g = fh50[fh50["parent_id"] == pid]["end_subspace_dist"].to_numpy()
        ax.scatter(np.full(len(vals_g), i) + rng.uniform(-0.15, 0.0, size=len(vals_g)), vals_g, s=22, alpha=0.75, color="#1f77b4", label="Global (n=6/parent)" if i == 0 else "")
        vals_t = tw50[tw50["parent_id"] == pid]["end_subspace_dist"].to_numpy()
        if len(vals_t) > 0:
            ax.scatter(np.full(len(vals_t), i) + rng.uniform(0.02, 0.17, size=len(vals_t)), vals_t, s=26, alpha=0.85, marker="^", color="#d62728", label="Tensor-wise (n=4/parent)" if i == 0 else "")
    ax.axhline(0.01, color="#666666", linestyle=":", lw=1.1, label="Jump threshold (0.01)")
    ax.set_yscale("log")
    ax.set_ylim(1e-3, 0.6)
    ax.set_xticks(xp)
    ax.set_xticklabels(parents, fontsize=8.5)
    ax.set_xlabel("Confirmatory parent seed (forked at step 50)")
    ax.set_ylabel("Final subspace distance ($t+5{,}000$)")
    ax.set_title("C. Step-50 jumps cluster by parent", fontweight="bold", loc="left")
    ax.grid(True, which="major", alpha=0.25, linestyle=":")
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")

    fig.tight_layout(w_pad=2.0)
    out_fig = root.parent / "paper" / "figures" / "final_fig6_fixed_horizon.png"
    fig.savefig(out_fig, dpi=300, bbox_inches="tight")
    print(f"Saved {out_fig}")


if __name__ == "__main__":
    main()
