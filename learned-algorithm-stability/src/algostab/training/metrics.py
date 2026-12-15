"""Functional loss and accuracy evaluation helpers."""

from __future__ import annotations

import torch

from algostab.training.optimizer import cross_entropy_high_precision


@torch.inference_mode()
def evaluate_loss_and_accuracy(
    model: torch.nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
) -> tuple[float, float]:
    """Evaluate cross-entropy loss and top-1 accuracy on (x, y)."""
    was_training = model.training
    model.eval()
    logits = model(x)[:, -1, :]
    loss = float(cross_entropy_high_precision(logits, y).item())
    acc = float((logits.argmax(dim=-1) == y).float().mean().item())
    if was_training:
        model.train()
    return loss, acc
