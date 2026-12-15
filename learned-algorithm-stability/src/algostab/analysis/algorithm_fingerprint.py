"""Continuous algorithm fingerprint and coarse classification."""

from __future__ import annotations

from typing import Mapping

import torch

from algostab.analysis.clock_metrics import compute_clock_pizza_metrics
from algostab.analysis.fourier_analysis import compute_embedding_fourier_metrics


def compute_algorithm_fingerprint(
    model: torch.nn.Module,
    modulus: int,
    diff_vocab: bool = False,
    eqn_sign: bool = False,
) -> dict[str, float]:
    """Construct continuous mechanism fingerprint for a model checkpoint."""
    cp = compute_clock_pizza_metrics(model, modulus, diff_vocab=diff_vocab, eqn_sign=eqn_sign)
    fourier = compute_embedding_fourier_metrics(model, modulus)
    return {
        **cp,
        **fourier,
        "param_norm": float(model.parameters_norm()),
    }


def classify_algorithm(
    fingerprint: Mapping[str, float],
    pizza_grad_thresh: float = 0.85,
    clock_grad_thresh: float = 0.65,
    clock_dist_thresh: float = 0.65,
    pizza_dist_thresh: float = 0.55,
) -> str:
    """Coarse 3-way algorithm classification ('pizza', 'clock', or 'mixed')."""
    gs = float(fingerprint["gradient_symmetricity"])
    di = float(fingerprint["distance_irrelevance"])
    if gs >= pizza_grad_thresh and di <= pizza_dist_thresh:
        return "pizza"
    if gs <= clock_grad_thresh and di >= clock_dist_thresh:
        return "clock"
    return "mixed"
