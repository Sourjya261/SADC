"""Functional agreement S_func between two models over a dataset."""

from __future__ import annotations

import torch


@torch.inference_mode()
def compute_functional_agreement(
    model_a: torch.nn.Module,
    model_b: torch.nn.Module,
    inputs: torch.Tensor,
) -> dict[str, float]:
    """Compute prediction agreement and logit L2 distance over inputs."""
    dev_a = next(model_a.parameters()).device
    dev_b = next(model_b.parameters()).device
    model_a.eval()
    model_b.eval()
    logits_a = model_a(inputs.to(dev_a))[:, -1, :].cpu()
    logits_b = model_b(inputs.to(dev_b))[:, -1, :].cpu()

    preds_a = logits_a.argmax(dim=-1)
    preds_b = logits_b.argmax(dim=-1)
    s_func = float((preds_a == preds_b).float().mean().item())
    logit_l2 = float(torch.norm(logits_a - logits_b, dim=-1).mean().item())
    return {
        "functional_agreement": s_func,
        "mean_logit_l2": logit_l2,
    }
