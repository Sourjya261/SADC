"""Complete training-state checkpointing with RNG and cryptographic hashes."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import torch

from algostab.utils.hashing import hash_config, hash_state_dict
from algostab.utils.reproducibility import capture_rng_state


def save_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    global_step: int,
    config: Mapping[str, Any],
    dataset_meta: Mapping[str, Any],
    metrics: Mapping[str, Any] | None = None,
    rng_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Save full training state required for deterministic resume and forking."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    model_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    opt_sd = optimizer.state_dict()
    sched_sd = scheduler.state_dict()
    rng = rng_state if rng_state is not None else capture_rng_state()

    model_hash = hash_state_dict(model_sd)
    optimizer_hash = hash_state_dict(opt_sd)
    config_hash = hash_config(config)

    payload: dict[str, Any] = {
        "model_state_dict": model_sd,
        "optimizer_state_dict": opt_sd,
        "scheduler_state_dict": sched_sd,
        "global_step": int(global_step),
        "rng_state": rng,
        "config": dict(config),
        "dataset_meta": dict(dataset_meta),
        "metrics": dict(metrics or {}),
        "model_hash": model_hash,
        "optimizer_hash": optimizer_hash,
        "config_hash": config_hash,
    }
    torch.save(payload, out_path)
    return {
        "path": str(out_path),
        "global_step": int(global_step),
        "model_hash": model_hash,
        "optimizer_hash": optimizer_hash,
        "config_hash": config_hash,
    }


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    """Load a full training-state checkpoint."""
    return torch.load(Path(path), map_location=map_location, weights_only=False)
