"""Parent-level and branch-level statistical aggregation with cluster bootstrap."""

from __future__ import annotations

import numpy as np
import pandas as pd


def cluster_bootstrap_ci(
    df: pd.DataFrame,
    value_col: str,
    cluster_col: str = "parent_id",
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Compute mean and (1 - alpha) cluster-bootstrap CI resampling by parent_id."""
    clusters = [grp[value_col].to_numpy(dtype=np.float64) for _, grp in df.groupby(cluster_col)]
    if not clusters:
        return float("nan"), float("nan"), float("nan")
    obs_mean = float(np.mean(np.concatenate(clusters)))
    if len(clusters) == 1:
        return obs_mean, obs_mean, obs_mean

    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_boot, dtype=np.float64)
    n_clusters = len(clusters)
    for i in range(n_boot):
        idx = rng.integers(0, n_clusters, size=n_clusters)
        sample = np.concatenate([clusters[j] for j in idx])
        boot_means[i] = np.mean(sample)

    lo = float(np.quantile(boot_means, alpha / 2))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2))
    return obs_mean, lo, hi


def summarize_by_step_and_alpha(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize branch-level and parent-clustered metrics by (fork_step, alpha)."""
    rows = []
    for (step, alpha), grp in df.groupby(["fork_step", "alpha"]):
        d_mean, d_lo, d_hi = cluster_bootstrap_ci(grp, "algorithm_distance")
        s_mean, s_lo, s_hi = cluster_bootstrap_ci(grp, "functional_agreement")
        match_rate = float(grp["algorithm_class_match"].astype(float).mean())
        val_acc_mean = float(grp["val_acc"].mean())
        rows.append(
            {
                "fork_step": int(step),
                "alpha": float(alpha),
                "n_branches": int(len(grp)),
                "n_parents": int(grp["parent_id"].nunique()),
                "val_acc_mean": val_acc_mean,
                "S_func_mean": s_mean,
                "S_func_ci_lo": s_lo,
                "S_func_ci_hi": s_hi,
                "D_alg_mean": d_mean,
                "D_alg_ci_lo": d_lo,
                "D_alg_ci_hi": d_hi,
                "class_match_rate": match_rate,
            }
        )
    return pd.DataFrame(rows).sort_values(["fork_step", "alpha"]).reset_index(drop=True)
