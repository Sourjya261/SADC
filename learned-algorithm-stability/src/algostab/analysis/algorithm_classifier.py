"""Predict final algorithm properties from intermediate checkpoints (H4)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, r2_score


FEATURE_COLS = [
    "distance_irrelevance",
    "gradient_symmetricity",
    "circularity",
    "fourier_top1_ratio",
    "fourier_topk_ratio",
    "val_acc",
]


def evaluate_parent_split_prediction(
    df: pd.DataFrame,
    target_col: str = "branch_grad_sym",
    feature_cols: list[str] | None = None,
) -> dict[str, float]:
    """Leave-one-parent-out cross-validation predicting final target from features."""
    cols = feature_cols or FEATURE_COLS
    parents = sorted(df["parent_id"].unique())
    if len(parents) < 2:
        return {"n_parents": float(len(parents)), "r2": float("nan"), "mae": float("nan")}

    preds_all = []
    trues_all = []
    for held_out in parents:
        tr = df[df["parent_id"] != held_out]
        te = df[df["parent_id"] == held_out]
        reg = Ridge(alpha=1.0)
        reg.fit(tr[cols].to_numpy(), tr[target_col].to_numpy())
        preds_all.append(reg.predict(te[cols].to_numpy()))
        trues_all.append(te[target_col].to_numpy())

    y_pred = np.concatenate(preds_all)
    y_true = np.concatenate(trues_all)
    return {
        "n_parents": float(len(parents)),
        "r2": float(r2_score(y_true, y_pred)),
        "mae": float(np.mean(np.abs(y_true - y_pred))),
    }
