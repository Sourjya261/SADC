"""Parent model trainer with deterministic state and checkpointing."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import torch

from algostab.data.splits import FixedDatasetSplit
from algostab.models.model_factory import build_model
from algostab.training.checkpoint import save_checkpoint
from algostab.training.metrics import evaluate_loss_and_accuracy
from algostab.training.optimizer import build_optimizer_and_scheduler, cross_entropy_high_precision
from algostab.utils.logging import ExperimentLogger
from algostab.utils.reproducibility import resolve_device, set_seed


def train_parent(
    config: Mapping[str, Any],
    split: FixedDatasetSplit,
    seed: int,
    run_id: str,
    checkpoint_dir: str | Path,
    log_dir: str | Path,
    checkpoint_steps: list[int] | None = None,
    checkpoint_interval: int | None = None,
    eval_interval: int = 500,
) -> dict[str, Any]:
    """Train a parent model from scratch and save full-state checkpoints."""
    device = resolve_device(str(config.get("accelerator", "auto")))
    set_seed(seed)

    model = build_model(config, d_vocab=split.dataset.vocab, n_ctx=split.dataset.dim).to(device)
    optimizer, scheduler = build_optimizer_and_scheduler(model, config)

    x_train = split.x_train.to(device)
    y_train = split.y_train.to(device)
    x_test = split.x_test.to(device)
    y_test = split.y_test.to(device)

    total_steps = int(config.get("epoch", config.get("total_steps", 20000)))
    ckpt_set = set(checkpoint_steps or [])
    ckpt_dir = Path(checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    logger = ExperimentLogger(log_dir=log_dir, run_id=run_id)

    run_config = {**dict(config), "seed": seed, "run_id": run_id}
    dataset_meta = split.metadata()

    saved_checkpoints: list[dict[str, Any]] = []

    if 0 in ckpt_set:
        tr_loss, tr_acc = evaluate_loss_and_accuracy(model, x_train, y_train)
        te_loss, te_acc = evaluate_loss_and_accuracy(model, x_test, y_test)
        info = save_checkpoint(
            path=ckpt_dir / f"step_{0:06d}.pt",
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            global_step=0,
            config=run_config,
            dataset_meta=dataset_meta,
            metrics={"train_loss": tr_loss, "train_acc": tr_acc, "val_loss": te_loss, "val_acc": te_acc},
        )
        saved_checkpoints.append(info)

    for step in range(1, total_steps + 1):
        model.train()
        out = model(x_train)[:, -1, :]
        loss = cross_entropy_high_precision(out, y_train)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

        should_eval = (step % eval_interval == 0) or (step == total_steps) or (step in ckpt_set)
        should_ckpt = (step in ckpt_set) or (
            checkpoint_interval is not None and checkpoint_interval > 0 and step % checkpoint_interval == 0
        ) or (step == total_steps)

        if should_eval or should_ckpt:
            tr_acc = float((out.detach().argmax(dim=-1) == y_train).float().mean().item())
            te_loss, te_acc = evaluate_loss_and_accuracy(model, x_test, y_test)
            norm = model.parameters_norm()
            metrics = {
                "step": step,
                "train_loss": float(loss.item()),
                "train_acc": tr_acc,
                "val_loss": te_loss,
                "val_acc": te_acc,
                "param_norm": norm,
            }
            logger.log_metrics(metrics)

            if should_ckpt:
                info = save_checkpoint(
                    path=ckpt_dir / f"step_{step:06d}.pt",
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    global_step=step,
                    config=run_config,
                    dataset_meta=dataset_meta,
                    metrics=metrics,
                )
                saved_checkpoints.append(info)

    return {
        "run_id": run_id,
        "seed": seed,
        "total_steps": total_steps,
        "saved_checkpoints": saved_checkpoints,
        "final_metrics": metrics,
    }
