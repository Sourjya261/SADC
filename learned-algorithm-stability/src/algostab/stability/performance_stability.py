"""Performance agreement delta_L and delta_acc between branch and parent."""

from __future__ import annotations

from typing import Mapping


def compute_performance_agreement(
    branch_metrics: Mapping[str, float],
    parent_metrics: Mapping[str, float],
) -> dict[str, float]:
    """Compute absolute validation loss and accuracy differences."""
    b_loss = float(branch_metrics["val_loss"])
    p_loss = float(parent_metrics["val_loss"])
    b_acc = float(branch_metrics["val_acc"])
    p_acc = float(parent_metrics["val_acc"])
    return {
        "delta_val_loss": abs(b_loss - p_loss),
        "delta_val_acc": abs(b_acc - p_acc),
    }
