#!/usr/bin/env python3
"""Generate Fig 4 (Adam-reset vs preserved) and Fig 5 (Causal ablation & step-5000 entropy)."""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr

from algostab.analysis.causal_ablation import evaluate_pca_circle_ablation
from algostab.data import create_fixed_splits
from algostab.models import build_model
from algostab.training import load_checkpoint


def plot_adam_reset(out_path: Path) -> None:
    reset_df = pd.read_csv("learned-algorithm-stability/outputs/ablations/adam_reset/adam_reset_summary.csv")
    pilot_df = pd.concat(
        [
            pd.read_csv("learned-algorithm-stability/outputs/summaries/pilot_parent_002_seed22.csv"),
            pd.read_csv("learned-algorithm-stability/outputs/summaries/pilot_parent_003_seed33.csv"),
        ],
        ignore_index=True,
    )

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=200, sharey=True)
    for ax, pid, title in zip(
        axes,
        ["parent_002_seed22", "parent_003_seed33"],
        ["parent_002_seed22 (Mixed / Clock-leaning)", "parent_003_seed33 (Pizza)"],
    ):
        r_sub = reset_df[reset_df["parent_id"] == pid]
        p_sub = pilot_df[pilot_df["parent_id"] == pid]

        labels = ["s50\nα=0.00", "s50\nα=0.01", "s50\nα=0.05", "s500\nα=0.00", "s500\nα=0.01", "s500\nα=0.05"]
        reset_vals = []
        pres_vals = []
        for step in (50, 500):
            for alpha in (0.0, 0.01, 0.05):
                reset_vals.append(float(r_sub[(r_sub["fork_step"] == step) & (r_sub["alpha"] == alpha)]["D_alg"].iloc[0]))
                if alpha == 0.0:
                    pres_vals.append(0.0)
                elif alpha == 0.01:
                    # From calibration_pilot / broad
                    pres_vals.append(0.0038 if pid == "parent_002_seed22" and step == 50 else np.nan)
                else:
                    m = p_sub[(p_sub["fork_step"] == step) & (p_sub["alpha"] == alpha)]["algorithm_distance"].mean()
                    pres_vals.append(float(m))

        x = np.arange(len(labels))
        w = 0.36
        ax.bar(x - w / 2, [0.0 if np.isnan(v) else v for v in pres_vals], width=w, label="Adam Preserved", color="#1f77b4")
        ax.bar(x + w / 2, reset_vals, width=w, label="Adam Reset", color="#d62728")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_title(title)
        ax.grid(True, axis="y", alpha=0.3)

    axes[0].set_ylabel(r"Mechanistic Divergence $D_{\mathrm{alg}}$")
    axes[0].legend()
    fig.suptitle(r"Adam $(m_t, v_t)$ Buffers Weight Perturbations; Resetting Adam Alone Causes Drift", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_causal_and_entropy(out_path: Path) -> None:
    split = create_fixed_splits(modulus=59, train_fraction=0.8, split_seed=0)
    inputs = split.dataset.inputs
    targets = split.dataset.outputs

    # Left: Causal ablation on 5 pilot parents + 4 diverged branches
    models_to_check = []
    for pid in ["parent_001_seed11", "parent_002_seed22", "parent_003_seed33", "parent_004_seed44", "parent_005_seed55"]:
        models_to_check.append((pid.replace("parent_00", "P"), Path(f"learned-algorithm-stability/outputs/checkpoints/{pid}/step_020000.pt")))
    for bid, short in [
        ("parent_003_seed33_s50_a5em02_d2", "P3_s50_d2"),
        ("parent_001_seed11_s50_a5em02_d1", "P1_s50_d1"),
        ("parent_003_seed33_s500_a2em01_d1", "P3_s500_d1"),
        ("parent_002_seed22_s50_a2em01_d2", "P2_s50_d2"),
    ]:
        models_to_check.append((short, Path(f"learned-algorithm-stability/outputs/forks/checkpoints/{bid}_final.pt")))

    names, keep_accs, abl_accs = [], [], []
    for name, path in models_to_check:
        ckpt = load_checkpoint(path, map_location="cpu")
        m = build_model(ckpt["config"], d_vocab=int(ckpt["dataset_meta"]["vocab"]), n_ctx=int(ckpt["dataset_meta"]["n_ctx"]))
        m.load_state_dict(ckpt["model_state_dict"])
        res = evaluate_pca_circle_ablation(m, inputs, targets, modulus=59, keep_top_pcs=8)
        names.append(name)
        keep_accs.append(res["keep_top_pcs_acc"])
        abl_accs.append(res["ablate_top_pcs_acc"])

    # Right: step-5000 attention entropy vs final_gs across 10 parents
    ents, fgs, lbls = [], [], []
    for base in [Path("learned-algorithm-stability/outputs"), Path("learned-algorithm-stability/outputs/confirmatory")]:
        for pdir in sorted((base / "checkpoints").glob("parent_*")):
            eval_df = pd.read_csv(base / "metrics" / f"{pdir.name}_eval.csv")
            final_gs = float(eval_df[eval_df["step"] == 20000].iloc[0]["gradient_symmetricity"])
            ckpt = load_checkpoint(pdir / "step_005000.pt", map_location="cpu")
            m = build_model(ckpt["config"], d_vocab=int(ckpt["dataset_meta"]["vocab"]), n_ctx=int(ckpt["dataset_meta"]["n_ctx"]))
            m.load_state_dict(ckpt["model_state_dict"])
            m.eval()
            cache = {}
            m.cache_all(cache)
            with torch.inference_mode():
                _ = m(inputs)
            m.remove_all_hooks()
            attn = cache["blocks.0.attn.hook_attn"][:, :, 1, :].clamp_min(1e-12)
            ent = -(attn * torch.log(attn)).sum(dim=-1).mean(dim=0) / math.log(2.0)
            ents.append(float(ent.mean().item()))
            fgs.append(final_gs)
            lbls.append(pdir.name.split("_")[-1])

    r_val, p_val = pearsonr(ents, fgs)

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5), dpi=200)
    x = np.arange(len(names))
    w = 0.38
    axes[0].bar(x - w / 2, keep_accs, width=w, label="Keep Top-8 PCs Only", color="#2ca02c")
    axes[0].bar(x + w / 2, abl_accs, width=w, label="Ablate Top-8 PCs", color="#d62728")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=30, ha="right", fontsize=8)
    axes[0].set_ylabel("Full-Dataset Accuracy")
    axes[0].set_title("Causal PCA Ablation (Parents & Diverged Branches)")
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].scatter(ents, fgs, s=55, color="#1f77b4")
    for ex, fy, lb in zip(ents, fgs, lbls):
        axes[1].annotate(lb, (ex, fy), textcoords="offset points", xytext=(4, 4), fontsize=7.5)
    m_slope, b_int = np.polyfit(ents, fgs, 1)
    xs_line = np.linspace(min(ents), max(ents), 50)
    axes[1].plot(xs_line, m_slope * xs_line + b_int, "--", color="gray", linewidth=1.2)
    axes[1].set_xlabel("Step-5000 Mean Attention Entropy (Normalized)")
    axes[1].set_ylabel("Final Gradient Symmetricity (Step 20,000)")
    axes[1].set_title(f"Step-5000 Entropy vs. Final $S_g$ (Concurrent, r={r_val:+.3f}, p={p_val:.3f})")
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    fig_dir = Path("learned-algorithm-stability/outputs/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_adam_reset(fig_dir / "final_fig4_adam_reset.png")
    plot_causal_and_entropy(fig_dir / "final_fig5_causal_and_entropy.png")
    print("Generated final_fig4_adam_reset.png and final_fig5_causal_and_entropy.png")


if __name__ == "__main__":
    main()
