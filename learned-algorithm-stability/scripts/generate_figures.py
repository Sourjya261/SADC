#!/usr/bin/env python3
"""Generate publication-style pilot figures from parent evals and sweep CSVs."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from algostab.stability.statistical_analysis import summarize_by_step_and_alpha


def plot_parent_trajectories(metrics_dir: Path, out_path: Path) -> None:
    eval_files = sorted(metrics_dir.glob("parent_*_eval.csv"))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), dpi=200)

    for p in eval_files:
        df = pd.read_csv(p)
        label = p.stem.replace("_eval", "")
        steps = df["step"].replace(0, 1)  # avoid log(0)
        axes[0].plot(steps, df["val_acc"], marker="o", markersize=3, label=label)
        axes[1].plot(steps, df["gradient_symmetricity"], marker="o", markersize=3, label=label)
        axes[2].plot(steps, df["distance_irrelevance"], marker="o", markersize=3, label=label)

    titles = ["Validation Accuracy", "Gradient Symmetricity (Pizza-like ↑)", "Distance Irrelevance (Clock-like ↑)"]
    for ax, title in zip(axes, titles):
        ax.set_xscale("log")
        ax.set_xlabel("Training Step (log scale)")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.axvline(50, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)
        ax.axvline(150, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)
        ax.axvline(500, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)

    axes[0].set_ylim(-0.05, 1.05)
    axes[2].legend(fontsize=8, loc="lower left")
    fig.suptitle("Parent Training Trajectories (attn_coeff = 0.70, 5 Seeds)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_temporal_stability(summary: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.8, 4.5), dpi=200)
    for alpha, grp in summary.groupby("alpha"):
        grp = grp.sort_values("fork_step")
        x = grp["fork_step"].to_numpy()
        y = grp["D_alg_mean"].to_numpy()
        yerr_lo = np.maximum(0.0, y - grp["D_alg_ci_lo"].to_numpy())
        yerr_hi = np.maximum(0.0, grp["D_alg_ci_hi"].to_numpy() - y)
        ax.errorbar(
            x,
            y,
            yerr=[yerr_lo, yerr_hi],
            marker="o",
            capsize=4,
            linewidth=2,
            label=f"α = {alpha:.2f}",
        )

    ax.set_xticks([50, 150, 500])
    ax.set_xticklabels(["50\n(Pre-grok, acc=0)", "150\n(Emerging, acc≈0.8)", "500\n(Post-grok, acc=1.0)"])
    ax.set_xlabel("Fork Checkpoint Step")
    ax.set_ylabel(r"Mechanistic Divergence $D_{\mathrm{alg}}$ (Mean ± 95% Cluster CI)")
    ax.set_title("H1: Algorithmic Sensitivity Drops Sharply Before Full Generalization")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_functional_mechanistic_separation(df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), dpi=200)

    # Left: D_alg vs S_func
    for step, color in [(50, "#d62728"), (150, "#ff7f0e"), (500, "#1f77b4")]:
        sub = df[df["fork_step"] == step]
        axes[0].scatter(
            sub["algorithm_distance"],
            sub["functional_agreement"],
            alpha=0.8,
            s=45,
            color=color,
            label=f"step={step}",
        )
    axes[0].set_xlabel(r"Mechanistic Distance $D_{\mathrm{alg}}$")
    axes[0].set_ylabel(r"Functional Agreement $S_{\mathrm{func}}$")
    axes[0].set_ylim(0.95, 1.01)
    axes[0].set_title(r"H2: Identical Function ($S_{\mathrm{func}}=1.0$) with Divergent Mechanisms")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    # Right: Mechanism phase space (dist_irrel vs grad_sym)
    for parent_id, marker in [("parent_001_seed11", "o"), ("parent_002_seed22", "s"), ("parent_003_seed33", "^")]:
        sub = df[df["parent_id"] == parent_id]
        axes[1].scatter(
            sub["branch_dist_irrel"],
            sub["branch_grad_sym"],
            c=sub["fork_step"],
            cmap="viridis",
            marker=marker,
            s=45,
            alpha=0.85,
            label=parent_id,
        )
    axes[1].set_xlabel("Distance Irrelevance")
    axes[1].set_ylabel("Gradient Symmetricity")
    axes[1].set_title("Branch Final Fingerprints Across Parents (Color = Fork Step)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate pilot figures.")
    parser.add_argument("--outputs-dir", type=Path, default=Path("learned-algorithm-stability/outputs"))
    args = parser.parse_args()

    fig_dir = args.outputs_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    plot_parent_trajectories(args.outputs_dir / "metrics", fig_dir / "fig1_parent_trajectories.png")

    pilot_csvs = sorted((args.outputs_dir / "summaries").glob("pilot_parent_*.csv"))
    df = pd.concat([pd.read_csv(p) for p in pilot_csvs], ignore_index=True)
    summary = summarize_by_step_and_alpha(df)

    plot_temporal_stability(summary, fig_dir / "fig2_temporal_stability.png")
    plot_functional_mechanistic_separation(df, fig_dir / "fig3_functional_mechanistic_separation.png")
    print(f"Generated 3 figures in {fig_dir}")


if __name__ == "__main__":
    main()
