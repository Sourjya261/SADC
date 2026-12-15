"""Forked branch continuation trainer."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from algostab.data.splits import FixedDatasetSplit
from algostab.forking.fork_manager import build_branch_manifest
from algostab.forking.perturbations import apply_weight_perturbation
from algostab.forking.state_restore import restore_training_state
from algostab.training.checkpoint import save_checkpoint
from algostab.training.metrics import evaluate_loss_and_accuracy
from algostab.training.optimizer import cross_entropy_high_precision
from algostab.utils.logging import ExperimentLogger
from algostab.utils.reproducibility import resolve_device


def run_fork_branch(
    parent_id: str,
    branch_id: str,
    checkpoint_path: str | Path,
    split: FixedDatasetSplit,
    alpha: float,
    perturbation_seed: int,
    continuation_steps: int,
    output_dir: str | Path,
    accelerator: str = "auto",
    eval_interval: int = 500,
    reset_optimizer: bool = False,
) -> dict[str, Any]:
    """Restore a parent checkpoint, apply weight perturbation, and continue training."""
    device = resolve_device(accelerator)
    restored = restore_training_state(checkpoint_path, device=device)
    model = restored["model"]
    optimizer = restored["optimizer"]
    scheduler = restored["scheduler"]
    start_step = restored["global_step"]
    config = restored["config"]
    dataset_meta = restored["dataset_meta"]
    parent_ckpt = restored["checkpoint"]

    if reset_optimizer:
        optimizer.state.clear()

    if dataset_meta["dataset_hash"] != split.dataset_hash:
        raise ValueError(
            f"Dataset hash mismatch: checkpoint={dataset_meta['dataset_hash']} vs split={split.dataset_hash}"
        )

    pert_info = apply_weight_perturbation(model, alpha=alpha, perturbation_seed=perturbation_seed)

    x_train = split.x_train.to(device)
    y_train = split.y_train.to(device)
    x_test = split.x_test.to(device)
    y_test = split.y_test.to(device)

    out_dir = Path(output_dir)
    logger = ExperimentLogger(log_dir=out_dir / "logs", run_id=branch_id)
    end_step = start_step + int(continuation_steps)

    last_metrics: dict[str, Any] = {}
    for step in range(start_step + 1, end_step + 1):
        model.train()
        out = model(x_train)[:, -1, :]
        loss = cross_entropy_high_precision(out, y_train)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

        if (step - start_step) % eval_interval == 0 or step == end_step:
            tr_acc = float((out.detach().argmax(dim=-1) == y_train).float().mean().item())
            te_loss, te_acc = evaluate_loss_and_accuracy(model, x_test, y_test)
            last_metrics = {
                "step": step,
                "train_loss": float(loss.item()),
                "train_acc": tr_acc,
                "val_loss": te_loss,
                "val_acc": te_acc,
                "param_norm": model.parameters_norm(),
            }
            logger.log_metrics(last_metrics)

    final_ckpt_info = save_checkpoint(
        path=out_dir / "checkpoints" / f"{branch_id}_final.pt",
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        global_step=end_step,
        config=config,
        dataset_meta=dataset_meta,
        metrics=last_metrics,
    )

    manifest = build_branch_manifest(
        branch_id=branch_id,
        parent_id=parent_id,
        parent_checkpoint_path=str(checkpoint_path),
        parent_checkpoint_info={
            "model_hash": parent_ckpt.get("model_hash"),
            "optimizer_hash": parent_ckpt.get("optimizer_hash"),
        },
        perturbation_info=pert_info,
        dataset_meta=dataset_meta,
        final_checkpoint_info=final_ckpt_info,
        start_step=start_step,
        end_step=end_step,
        final_metrics=last_metrics,
    )
    ExperimentLogger.write_manifest(out_dir / "manifests" / f"{branch_id}.json", manifest)
    return manifest
