"""Causal ablation diagnostics on embedding principal/Fourier components."""

from __future__ import annotations

import copy

import numpy as np
import torch
from sklearn.decomposition import PCA


@torch.inference_mode()
def evaluate_pca_circle_ablation(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    modulus: int,
    keep_top_pcs: int = 8,
) -> dict[str, float]:
    """Keep only top-k embedding PCs (or ablate them) and measure accuracy."""
    dev = next(model.parameters()).device
    x = inputs.to(dev)
    y = targets.to(dev)

    model.eval()
    base_acc = float((model(x)[:, -1, :].argmax(dim=-1) == y).float().mean().item())

    we = model.embed.W_E.detach().cpu().numpy().T  # (d_vocab, d_model)
    n_comp = min(20, we.shape[0], we.shape[1])
    pca = PCA(n_components=n_comp)
    we_pca = pca.fit_transform(we)

    # 1. Keep only top-k PCs
    m_keep = copy.deepcopy(model).cpu()
    we_keep = we_pca.copy()
    we_keep[:, keep_top_pcs:] = 0.0
    m_keep.embed.W_E.data = torch.tensor(pca.inverse_transform(we_keep).T, dtype=m_keep.embed.W_E.dtype)
    keep_acc = float((m_keep(inputs.cpu())[:, -1, :].argmax(dim=-1) == targets.cpu()).float().mean().item())

    # 2. Ablate top-k PCs (keep only remaining PCs)
    m_abl = copy.deepcopy(model).cpu()
    we_abl = we_pca.copy()
    we_abl[:, :keep_top_pcs] = 0.0
    m_abl.embed.W_E.data = torch.tensor(pca.inverse_transform(we_abl).T, dtype=m_abl.embed.W_E.dtype)
    ablate_acc = float((m_abl(inputs.cpu())[:, -1, :].argmax(dim=-1) == targets.cpu()).float().mean().item())

    return {
        "base_acc": base_acc,
        "keep_top_pcs_acc": keep_acc,
        "ablate_top_pcs_acc": ablate_acc,
        "causal_drop": base_acc - ablate_acc,
        "modulus": float(modulus),
    }
