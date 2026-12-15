"""Optimizer, LR scheduler, and high-precision cross-entropy loss."""

from __future__ import annotations

from typing import Any, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


class _HighPrecisionCrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        logits64 = logits.detach().to("cpu").to(torch.float64)
        labels_cpu = labels.detach().to("cpu")
        logprobs = F.log_softmax(logits64, dim=-1)
        n = logits64.shape[0]
        loss = -logprobs[torch.arange(n), labels_cpu].mean()
        probs = torch.exp(logprobs)
        probs[torch.arange(n), labels_cpu] -= 1.0
        probs /= n
        ctx.save_for_backward(probs.to(torch.float32))
        ctx.device = logits.device
        ctx.dtype = logits.dtype
        return loss.to(torch.float32).to(logits.device)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (grad_logits,) = ctx.saved_tensors
        return grad_logits.to(device=ctx.device, dtype=ctx.dtype) * grad_output, None


def cross_entropy_high_precision(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Float64 log-softmax cross-entropy that works on CPU, CUDA, and MPS."""
    if logits.device.type == "mps":
        return _HighPrecisionCrossEntropy.apply(logits, labels)
    logprobs = F.log_softmax(logits.to(torch.float64), dim=-1)
    prediction_logprobs = torch.gather(logprobs, index=labels[:, None], dim=-1)
    return -torch.mean(prediction_logprobs)


def build_optimizer_and_scheduler(
    model: nn.Module,
    config: Mapping[str, Any],
) -> tuple[optim.Optimizer, optim.lr_scheduler.LRScheduler]:
    """Build AdamW and 10-step linear warmup scheduler matching Clock/Pizza."""
    lr = float(config.get("lr", 1e-3))
    weight_decay = float(config.get("weight_decay", 2.0))
    opt = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay, betas=(0.9, 0.98))
    scheduler = optim.lr_scheduler.LambdaLR(opt, lambda step: min(step / 10, 1))
    return opt, scheduler
