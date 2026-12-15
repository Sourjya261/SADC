#!/usr/bin/env python3
"""Analyze Stage 2 (2x2 Weight vs Adam-moments factorial, 280 branches)."""
from __future__ import annotations

import glob
from pathlib import Path
import numpy as np
import pandas as pd


def cluster_boot_ci(
    df: pd.DataFrame,
    col: str,
    stat: str = "mean",
    n_boot: int = 4000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Parent-clustered bootstrap 95% CI."""
    rng = np.random.default_rng(seed)
    parents = sorted(df["parent_id"].unique())
    groups = [df[df["parent_id"] == p][col].to_numpy(dtype=float) for p in parents]
    all_vals = df[col].to_numpy(dtype=float)
    point = float(np.mean(all_vals) if stat == "mean" else np.median(all_vals))
    if len(parents) < 2:
        return point, point, point
    boots = np.empty(n_boot, dtype=float)
    n_p = len(parents)
    for b in range(n_boot):
        idx = rng.integers(0, n_p, size=n_p)
        sample = np.concatenate([groups[i] for i in idx])
        boots[b] = np.mean(sample) if stat == "mean" else np.median(sample)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return point, float(lo), float(hi)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out_dir = root / "outputs" / "stage2_factorial"
    files = sorted(glob.glob(str(out_dir / "s2_seed*.csv")))
    assert len(files) == 5, f"Expected 5 CSVs, found {len(files)}: {files}"

    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df.to_csv(out_dir / "stage2_all_280.csv", index=False)
    print(f"Loaded {len(df)} rows from {len(files)} files.")
    print("Conditions:", df["condition"].value_counts().to_dict())
    print("NaNs:", int(df.isna().sum().sum()))

    # Verify control restoration
    ctrl = df[df["condition"] == "control"]
    print(
        f"\nControl verification (n={len(ctrl)}): "
        f"max t0_logit_l2={ctrl['t0_logit_l2'].max():.2e}, "
        f"max end_logit_l2={ctrl['end_logit_l2'].max():.2e}, "
        f"max end_subspace_dist={ctrl['end_subspace_dist'].max():.2e}, "
        f"min end_S_func={ctrl['end_S_func'].min():.4f}"
    )

    # Verify paired t0_model_hash between weight_only and joint
    wo = df[df["condition"] == "weight_only"].set_index(["parent_id", "fork_step", "alpha", "pert_seed"])
    jt = df[df["condition"] == "joint"].set_index(["parent_id", "fork_step", "alpha", "pert_seed"])
    hash_match = (wo["t0_model_hash"] == jt["t0_model_hash"]).all()
    print(f"Paired weight_only vs joint t0_model_hash exact match: {hash_match} (n={len(wo)} pairs)")

    # Summary by fork_step x condition (averaging over alpha=0.05,0.10 for weight_only/joint)
    print("\n=== Mean [95% cluster-boot CI] by fork_step x condition ===")
    metrics = [
        "t0_subspace_dist", "end_subspace_dist",
        "t0_logit_l2", "end_logit_l2",
        "end_S_func", "end_val_acc",
        "end_delta_dist_irrel", "end_delta_grad_sym", "end_delta_circularity",
    ]
    summary_rows = []
    for step in sorted(df["fork_step"].unique()):
        for cond in ["control", "weight_only", "adam_reset", "joint"]:
            sub = df[(df["fork_step"] == step) & (df["condition"] == cond)]
            row = {"fork_step": step, "condition": cond, "n": len(sub)}
            for m in metrics:
                mu, lo, hi = cluster_boot_ci(sub, m, "mean")
                med, _, _ = cluster_boot_ci(sub, m, "median")
                row[f"{m}_mean"] = mu
                row[f"{m}_lo"] = lo
                row[f"{m}_hi"] = hi
                row[f"{m}_med"] = med
            summary_rows.append(row)
    sum_df = pd.DataFrame(summary_rows)
    sum_df.to_csv(out_dir / "stage2_condition_summary.csv", index=False)

    for step in sorted(df["fork_step"].unique()):
        print(f"\n--- Fork step {step} ---")
        for cond in ["control", "weight_only", "adam_reset", "joint"]:
            r = sum_df[(sum_df["fork_step"] == step) & (sum_df["condition"] == cond)].iloc[0]
            print(
                f"  {cond:11s} (n={int(r['n']):2d}): "
                f"t0_sub={r['t0_subspace_dist_mean']:.4f}, "
                f"end_sub={r['end_subspace_dist_mean']:.5f} [{r['end_subspace_dist_lo']:.5f}, {r['end_subspace_dist_hi']:.5f}], "
                f"t0_log={r['t0_logit_l2_mean']:.2f}, "
                f"end_log={r['end_logit_l2_mean']:.2f} [{r['end_logit_l2_lo']:.2f}, {r['end_logit_l2_hi']:.2f}], "
                f"end_Sfunc={r['end_S_func_mean']:.4f}, "
                f"|dDi|={r['end_delta_dist_irrel_mean']:.4f}, |dSg|={r['end_delta_grad_sym_mean']:.4f}"
            )

    # Paired interaction I = (Y_joint - Y_adam_reset) - (Y_weight_only - Y_control)
    ctrl_idx = df[df["condition"] == "control"].set_index(["parent_id", "fork_step"])
    ar_idx = df[df["condition"] == "adam_reset"].set_index(["parent_id", "fork_step"])

    inter_rows = []
    for (p, s, a, ps), j_row in jt.iterrows():
        w_row = wo.loc[(p, s, a, ps)]
        c_row = ctrl_idx.loc[(p, s)]
        a_row = ar_idx.loc[(p, s)]
        rec = {"parent_id": p, "fork_step": s, "alpha": a, "pert_seed": ps}
        for m in metrics:
            y_j = float(j_row[m])
            y_ar = float(a_row[m])
            y_wo = float(w_row[m])
            y_c = float(c_row[m])
            rec[f"I_{m}"] = (y_j - y_ar) - (y_wo - y_c)
            rec[f"diff_joint_vs_wo_{m}"] = y_j - y_wo
            rec[f"diff_ar_vs_ctrl_{m}"] = y_ar - y_c
        inter_rows.append(rec)

    inter_df = pd.DataFrame(inter_rows)
    inter_df.to_csv(out_dir / "stage2_interactions.csv", index=False)

    print("\n=== Paired Interaction I = (Joint - AdamReset) - (WeightOnly - Control) ===")
    inter_sum = []
    for step in sorted(inter_df["fork_step"].unique()):
        sub = inter_df[inter_df["fork_step"] == step]
        row = {"fork_step": step, "n_pairs": len(sub)}
        for m in ["t0_subspace_dist", "end_subspace_dist", "t0_logit_l2", "end_logit_l2", "end_delta_dist_irrel", "end_delta_grad_sym"]:
            mu, lo, hi = cluster_boot_ci(sub, f"I_{m}", "mean")
            med, _, _ = cluster_boot_ci(sub, f"I_{m}", "median")
            row[f"I_{m}_mean"] = mu
            row[f"I_{m}_lo"] = lo
            row[f"I_{m}_hi"] = hi
            row[f"I_{m}_med"] = med
        inter_sum.append(row)
        print(
            f"  step={step:4d}: "
            f"I_end_sub={row['I_end_subspace_dist_mean']:+.5f} [{row['I_end_subspace_dist_lo']:+.5f}, {row['I_end_subspace_dist_hi']:+.5f}], "
            f"I_end_log={row['I_end_logit_l2_mean']:+.2f} [{row['I_end_logit_l2_lo']:+.2f}, {row['I_end_logit_l2_hi']:+.2f}], "
            f"I_|dDi|={row['I_end_delta_dist_irrel_mean']:+.4f} [{row['I_end_delta_dist_irrel_lo']:+.4f}, {row['I_end_delta_dist_irrel_hi']:+.4f}], "
            f"I_|dSg|={row['I_end_delta_grad_sym_mean']:+.4f} [{row['I_end_delta_grad_sym_lo']:+.4f}, {row['I_end_delta_grad_sym_hi']:+.4f}]"
        )
    pd.DataFrame(inter_sum).to_csv(out_dir / "stage2_interaction_summary.csv", index=False)

    # Also check by alpha
    print("\n=== By fork_step x alpha (weight_only vs joint) ===")
    for step in sorted(df["fork_step"].unique()):
        for alpha in [0.05, 0.10]:
            w_sub = df[(df["fork_step"] == step) & (df["condition"] == "weight_only") & (df["alpha"] == alpha)]
            j_sub = df[(df["fork_step"] == step) & (df["condition"] == "joint") & (df["alpha"] == alpha)]
            i_sub = inter_df[(inter_df["fork_step"] == step) & (inter_df["alpha"] == alpha)]
            print(
                f"  step={step:4d} alpha={alpha:.2f}: "
                f"WO end_sub={w_sub['end_subspace_dist'].mean():.5f}, J end_sub={j_sub['end_subspace_dist'].mean():.5f} | "
                f"WO end_log={w_sub['end_logit_l2'].mean():.2f}, J end_log={j_sub['end_logit_l2'].mean():.2f} | "
                f"I_sub={i_sub['I_end_subspace_dist'].mean():+.5f}, I_log={i_sub['I_end_logit_l2'].mean():+.2f}"
            )


if __name__ == "__main__":
    main()
