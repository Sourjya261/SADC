"""Branch manifest construction for full experiment provenance."""

from __future__ import annotations

from typing import Any, Mapping


def build_branch_manifest(
    branch_id: str,
    parent_id: str,
    parent_checkpoint_path: str,
    parent_checkpoint_info: Mapping[str, Any],
    perturbation_info: Mapping[str, Any],
    dataset_meta: Mapping[str, Any],
    final_checkpoint_info: Mapping[str, Any],
    start_step: int,
    end_step: int,
    final_metrics: Mapping[str, Any],
) -> dict[str, Any]:
    """Create a complete provenance manifest for a forked branch."""
    return {
        "branch_id": branch_id,
        "parent_id": parent_id,
        "parent_checkpoint_path": parent_checkpoint_path,
        "parent_model_hash": parent_checkpoint_info.get("model_hash"),
        "optimizer_state_hash": parent_checkpoint_info.get("optimizer_hash"),
        "dataset_hash": dataset_meta.get("dataset_hash"),
        "start_step": int(start_step),
        "end_step": int(end_step),
        "perturbation": dict(perturbation_info),
        "final_checkpoint_path": final_checkpoint_info.get("path"),
        "final_model_hash": final_checkpoint_info.get("model_hash"),
        "final_metrics": dict(final_metrics),
    }
