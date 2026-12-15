"""Fourier spectrum diagnostics for modular addition embeddings."""

from __future__ import annotations

import numpy as np
import torch


def compute_embedding_fourier_metrics(
    model: torch.nn.Module,
    modulus: int,
    top_k: int = 5,
) -> dict[str, float]:
    """Compute DFT power spectrum concentration and sparsity on token embeddings."""
    we = model.embed.W_E.detach().cpu().numpy()[:, :modulus]  # (d_model, modulus)
    fft = np.fft.rfft(we, axis=1)
    power = np.sum(np.abs(fft) ** 2, axis=0)
    # Exclude DC component (k=0)
    non_dc = power[1:]
    total_power = float(np.sum(non_dc))
    if total_power <= 0.0:
        return {
            "fourier_top1_ratio": 0.0,
            "fourier_topk_ratio": 0.0,
            "fourier_dominant_freq": 0.0,
            "fourier_entropy": 0.0,
        }

    probs = non_dc / total_power
    sorted_probs = np.sort(probs)[::-1]
    top1 = float(sorted_probs[0])
    topk = float(np.sum(sorted_probs[: min(top_k, len(sorted_probs))]))
    dom_freq = float(np.argmax(non_dc) + 1)
    nz = probs[probs > 1e-12]
    entropy = float(-np.sum(nz * np.log(nz)) / np.log(len(probs)))
    return {
        "fourier_top1_ratio": top1,
        "fourier_topk_ratio": topk,
        "fourier_dominant_freq": dom_freq,
        "fourier_entropy": entropy,
    }


def embedding_power_spectrum(model: torch.nn.Module, modulus: int) -> np.ndarray:
    """Normalized non-DC Fourier power spectrum of W_E over the token axis (length modulus//2)."""
    we = model.embed.W_E.detach().cpu().numpy()[:, :modulus]
    power = np.sum(np.abs(np.fft.rfft(we, axis=1)) ** 2, axis=0)[1:]
    total = power.sum()
    return power / total if total > 0 else power


def key_frequencies(spectrum: np.ndarray, rel_thresh: float = 0.25) -> frozenset[int]:
    """Frequencies (1-indexed) whose power is >= rel_thresh * max power."""
    if spectrum.max() <= 0:
        return frozenset()
    return frozenset(int(i) + 1 for i in np.where(spectrum >= rel_thresh * spectrum.max())[0])


def jaccard(a: frozenset[int], b: frozenset[int]) -> float:
    return len(a & b) / len(a | b) if (a | b) else 1.0
