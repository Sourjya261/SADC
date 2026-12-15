#!/usr/bin/env python3
"""Generate final combined 201-branch (8-parent) publication figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from algostab.stability.statistical_analysis import summarize_by_step_and_alpha


def main() -> None:
    out_dir = Path("learned-algorithm-stability/outputs/figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. All 10 parent trajectories
    eval_files = sorted(Path("learned-algorithm-stability/outputs/metrics").glob("parent_*_eval.csv")) + sorted(
        Path("learned-algorithm-stability/outputs/confirmatory/metrics").glob("parent_*_eval.csv")
    )
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), dpi=200)
    for idx, p in enumerate(eval_files):
        df_p = pd.read_csv(p)
        tag = "conf" if "confirmatory" in str(p) else "pilot"
        lbl = f"{tag}_{p.stem.replace('_eval', '')}"
        steps = df_p["step"].replace(0, 1)
        axes[0].plot(steps, df_p["val_acc"], marker="o", markersize=2.5, alpha=0.85, label=lbl)
        axes[1].plot(steps, df_p["gradient_symmetricity"], marker="o", markersize=2.5, alpha=0.85, label=lbl)
        axes[2].plot(steps, df_p["distance_irrelevance"], marker="o", markersize=2.5, alpha=0.85, label=lbl)

    titles = ["Validation Accuracy", "Gradient Symmetricity (Pizza-like ↑)", "Distance Irrelevance (Clock-like ↑)"]
    for ax, title in zip(axes, titles):
        ax.set_xscale("log")
        ax.set_xlabel("Training Step (log scale)")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        for s in (50, 150, 500, 5000):
            ax.axvline(s, color="gray", linestyle="--", linewidth=0.7, alpha=0.6)
    axes[0].set_ylim(-0.05, 1.05)
    axes[2].legend(fontsize=6.5, ncol=2, loc="lower left")
    fig.suptitle("All 10 Independent Parent Trajectories (attn_coeff = 0.70)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_dir / "final_fig1_all10_parents.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Combined 201-branch temporal stability (50, 150, 500, 5000)
    csvs = sorted(Path("learned-algorithm-stability/outputs/summaries").glob("pilot_parent_*.csv")) + sorted(
        Path("learned-algorithm-stability/outputs/confirmatory/summaries").glob("conf_parent_*.csv")
    )
    df = pd.concat([pd.read_csv(p) for p in csvs], ignore_index=True)
    summary = summarize_by_step_and_alpha(df)

    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=200)
    x_pos = np.arange(4)
    step_labels = ["50\n(Pre-grok\nacc=0)", "150\n(Emerging\nacc≈0.8)", "500\n(Post-grok\nacc=1.0)", "5000\n(Late\nacc=1.0)"]
    for alpha, grp in summary.groupby("alpha"):
        grp = grp.sort_values("fork_step")
        y = grp["D_alg_mean"].to_numpy()
        yerr_lo = np.maximum(0.0, y - grp["D_alg_ci_lo"].to_numpy())
        yerr_hi = np.maximum(0.0, grp["D_alg_ci_hi"].to_numpy() - y)
        ax.errorbar(
            x_pos,
            y,
            yerr=[yerr_lo, yerr_hi],
            marker="o",
            capsize=4,
            linewidth=2,
            label=f"α = {alpha:.2f}",
        )
    ax.axhline(0.0148, color="#444444", linestyle="--", linewidth=1.2, label="Within-run noise (15k→20k: 0.0148)")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(step_labels)
    ax.set_xlabel("Fork Checkpoint Step")
    ax.set_ylabel(r"Fingerprint Distance $D_{\mathrm{alg}}$ (Mean ± 95% Cluster CI)")
    ax.set_title("Progressive Mechanistic Stabilization Across 201 Branches (8 Parents)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "final_fig2_temporal_stability_201.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Per-branch D_alg distribution + final (D_i, S_g) across 201 branches (drop redundant S_func=1.0 panel)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=200)
    colors = {50: "#d62728", 150: "#ff7f0e", 500: "#1f77b4", 5000: "#2ca02c"}
    rng = np.random.default_rng(0)
    for idx_s, step in enumerate((50, 150, 500, 5000)):
        sub = df[df["fork_step"] == step]["algorithm_distance"].to_numpy()
        jitter = rng.uniform(-0.18, 0.18, size=len(sub))
        axes[0].scatter(
            np.full(len(sub), idx_s) + jitter,
            sub,
            alpha=0.55,
            s=22,
            color=colors[step],
        )
        q25, med, q75 = np.percentile(sub, [25, 50, 75])
        axes[0].plot([idx_s - 0.25, idx_s + 0.25], [med, med], color="black", linewidth=2.2)
        axes[0].plot([idx_s, idx_s], [q25, q75], color="black", linewidth=1.6)
    axes[0].axhline(0.0148, color="#444444", linestyle="--", linewidth=1.2, label="Within-run noise (0.0148)")
    axes[0].set_xticks([0, 1, 2, 3])
    axes[0].set_xticklabels(["50", "150", "500", "5,000"])
    axes[0].set_xlabel("Fork Checkpoint Step")
    axes[0].set_ylabel(r"Fingerprint Distance $D_{\mathrm{alg}}$ (Per-Branch)")
    axes[0].set_title(r"Per-Branch $D_{\mathrm{alg}}$ Distribution (Median & IQR)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8, loc="upper right")

    for step in (50, 150, 500, 5000):
        sub = df[df["fork_step"] == step]
        axes[1].scatter(
            sub["branch_dist_irrel"],
            sub["branch_grad_sym"],
            alpha=0.75,
            s=38,
            color=colors[step],
            label=f"step={step}",
        )
    axes[1].set_xlabel("Distance Irrelevance")
    axes[1].set_ylabel("Gradient Symmetricity")
    axes[1].set_title("Final Branch Fingerprints Across All 201 Branches")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_dir / "final_fig3_separation_201.png", bbox_inches="tight")
    plt.close(fig)
    print(f"Generated final 201-branch figures in {out_dir}")


if __name__ == "__main__":
    main()
