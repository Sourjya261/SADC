#!/usr/bin/env python3
"""Generate Figure 7: Stage 2 2x2 Weight vs Adam-Moments Factorial (280 branches)."""
from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out_dir = root / "outputs" / "stage2_factorial"
    fig_path = root.parent / "paper" / "figures" / "final_fig7_stage2_factorial.png"

    sum_df = pd.read_csv(out_dir / "stage2_condition_summary.csv")
    inter_df = pd.read_csv(out_dir / "stage2_interaction_summary.csv")

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8), dpi=300)
    steps = [50, 150, 500, 5000]
    x = np.arange(len(steps))
    step_labels = ["50", "150", "500", "5,000"]

    styles = {
        "weight_only": ("#1f77b4", "o", "-", "Weight-only (Adam preserved)"),
        "adam_reset": ("#ff7f0e", "s", "--", "Adam-reset only (no weight noise)"),
        "joint": ("#d62728", "^", "-", "Joint (weight noise + Adam reset)"),
    }

    # Panel A: end_subspace_dist (log scale, floor 5e-5 for plotting 0 at step 5000 adam_reset)
    ax = axes[0]
    for cond, (col, mk, ls, label) in styles.items():
        sub = sum_df[sum_df["condition"] == cond].set_index("fork_step").loc[steps]
        y = np.maximum(sub["end_subspace_dist_mean"].to_numpy(), 5e-5)
        lo = np.maximum(sub["end_subspace_dist_lo"].to_numpy(), 5e-5)
        hi = np.maximum(sub["end_subspace_dist_hi"].to_numpy(), 5e-5)
        yerr = np.vstack([np.maximum(0, y - lo), np.maximum(0, hi - y)])
        offset = {"weight_only": -0.08, "adam_reset": 0.0, "joint": 0.08}[cond]
        ax.errorbar(
            x + offset, y, yerr=yerr, color=col, marker=mk, linestyle=ls,
            linewidth=1.8, markersize=5.5, capsize=3, label=label,
        )
    ax.set_yscale("log")
    ax.set_ylim(3e-5, 0.35)
    ax.set_xticks(x)
    ax.set_xticklabels(step_labels)
    ax.set_xlabel("Fork step $t$")
    ax.set_ylabel("Final subspace distance ($t+5{,}000$)")
    ax.set_title("A. Representation divergence", fontweight="bold", loc="left")
    ax.grid(True, which="major", alpha=0.25, linestyle=":")
    ax.legend(frameon=False, fontsize=7.5, loc="lower left")

    # Panel B: end_logit_l2 (log scale)
    ax = axes[1]
    for cond, (col, mk, ls, label) in styles.items():
        sub = sum_df[sum_df["condition"] == cond].set_index("fork_step").loc[steps]
        y = np.maximum(sub["end_logit_l2_mean"].to_numpy(), 1e-2)
        lo = np.maximum(sub["end_logit_l2_lo"].to_numpy(), 1e-2)
        hi = np.maximum(sub["end_logit_l2_hi"].to_numpy(), 1e-2)
        yerr = np.vstack([np.maximum(0, y - lo), np.maximum(0, hi - y)])
        offset = {"weight_only": -0.08, "adam_reset": 0.0, "joint": 0.08}[cond]
        ax.errorbar(
            x + offset, y, yerr=yerr, color=col, marker=mk, linestyle=ls,
            linewidth=1.8, markersize=5.5, capsize=3,
        )
    ax.set_yscale("log")
    ax.set_ylim(0.03, 70.0)
    ax.set_xticks(x)
    ax.set_xticklabels(step_labels)
    ax.set_xlabel("Fork step $t$")
    ax.set_ylabel("Final logit $L_2$ distance ($t+5{,}000$)")
    ax.set_title("B. Functional logit divergence", fontweight="bold", loc="left")
    ax.grid(True, which="major", alpha=0.25, linestyle=":")

    # Panel C: Paired interaction I_end_subspace_dist + per-parent means at step 500
    ax = axes[2]
    inter_all = pd.read_csv(out_dir / "stage2_interactions.csv")
    sub_i = inter_df.set_index("fork_step").loc[steps]
    y_i = sub_i["I_end_subspace_dist_mean"].to_numpy()
    lo_i = sub_i["I_end_subspace_dist_lo"].to_numpy()
    hi_i = sub_i["I_end_subspace_dist_hi"].to_numpy()
    yerr_i = np.vstack([np.maximum(0, y_i - lo_i), np.maximum(0, hi_i - y_i)])
    ax.axhline(0.0, color="#444444", linewidth=1.0, linestyle="--")
    colors_i = ["#7f7f7f", "#7f7f7f", "#d62728", "#7f7f7f"]
    for idx_k in range(len(steps)):
        ax.errorbar(
            x[idx_k], y_i[idx_k],
            yerr=[[yerr_i[0, idx_k]], [yerr_i[1, idx_k]]],
            color=colors_i[idx_k], marker="D", markersize=6,
            linewidth=1.8, capsize=4, zorder=3,
        )
    s500_p = inter_all[inter_all["fork_step"] == 500].groupby("parent_id")["I_end_subspace_dist"].mean()
    for pid, val in s500_p.items():
        ax.scatter(x[2] + 0.16, val, s=26, color="#111111" if "105" not in pid else "#d62728", alpha=0.8, zorder=4)
    ax.annotate(
        "seed105 (+0.141)",
        xy=(x[2] + 0.16, float(s500_p.max())), xytext=(1.35, 0.132),
        fontsize=7.3, color="#d62728", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#d62728", lw=0.9),
    )
    ax.annotate(
        "seeds 101-104\n(+0.0009..+0.0033)",
        xy=(x[2] + 0.16, 0.002), xytext=(1.2, -0.055),
        fontsize=7.2, color="#333333",
        arrowprops=dict(arrowstyle="->", color="#555555", lw=0.8),
    )
    ax.set_xticks(x)
    ax.set_xticklabels(step_labels)
    ax.set_xlabel("Fork step $t$")
    ax.set_ylabel("Interaction $I_{\\mathrm{sub}}$ (95% CI)")
    ax.set_title("C. Weight $\\times$ Adam-reset interaction", fontweight="bold", loc="left")
    ax.set_ylim(-0.12, 0.16)
    ax.grid(True, which="major", alpha=0.25, linestyle=":")

    fig.tight_layout(w_pad=2.0)
    fig.savefig(fig_path, dpi=300, bbox_inches="tight")
    print(f"Saved {fig_path}")


if __name__ == "__main__":
    main()
