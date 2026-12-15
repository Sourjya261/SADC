"""Full training-state restoration for deterministic resume and forking."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from algostab.models.model_factory import build_model
from algostab.training.checkpoint import load_checkpoint
from algostab.training.optimizer import build_optimizer_and_scheduler
from algostab.utils.reproducibility import restore_rng_state


def restore_training_state(
    checkpoint_path: str | Path,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Restore model, optimizer, scheduler, step, and RNG state from a checkpoint."""
    target_device = torch.device(device)
    ckpt = load_checkpoint(checkpoint_path, map_location="cpu")

    config = ckpt["config"]
    dataset_meta = ckpt["dataset_meta"]
    model = build_model(
        config,
        d_vocab=int(dataset_meta["vocab"]),
        n_ctx=int(dataset_meta["n_ctx"]),
    ).to(target_device)
    model.load_state_dict(ckpt["model_state_dict"])

    optimizer, scheduler = build_optimizer_and_scheduler(model, config)
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    # Ensure Adam moment tensors reside on target_device (keep scalar step on CPU if so)
    for state in optimizer.state.values():
        for k, v in state.items():
            if isinstance(v, torch.Tensor) and k != "step":
                state[k] = v.to(target_device)

    scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    restore_rng_state(ckpt["rng_state"])

    return {
        "model": model,
        "optimizer": optimizer,
        "scheduler": scheduler,
        "global_step": int(ckpt["global_step"]),
        "config": config,
        "dataset_meta": dataset_meta,
        "checkpoint": ckpt,
    }
