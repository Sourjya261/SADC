"""Q_clock and Q_pizza logit Fraction of Variance Explained (FVE) diagnostics.

Vectorized implementation of Cell 21 in fjzzq2002/pizza/code/eval-main.ipynb.
"""

from __future__ import annotations

import copy
import math

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import explained_variance_score


def _dominant_freq(pc_vec: np.ndarray, modulus: int) -> float:
    """Find the dominant modular frequency step k in {1..modulus-1} for a PC."""
    vs = pc_vec[:modulus].copy()
    norm = float(np.sqrt(np.sum(vs * vs)))
    if norm == 0.0:
        return 2.0 * math.pi / modulus
    vs = vs / norm / math.sqrt(modulus)
    best_power = -1.0
    best_step = 1
    for step in range(1, modulus):
        vv = vs[(np.arange(modulus) * step) % modulus]
        angles = 2.0 * math.pi * np.arange(modulus) / modulus
        sa = np.sum(vv * (np.cos(angles) + 1j * np.sin(angles)))
        power = float(abs(sa) ** 2)
        if power > best_power:
            best_power = power
            best_step = step
    inv_step = pow(best_step, modulus - 2, modulus)
    return 2.0 * math.pi * inv_step / modulus


@torch.inference_mode()
def compute_logit_fve(
    model: torch.nn.Module,
    modulus: int,
    circle_idx: int = 0,
) -> dict[str, float]:
    """Isolate embedding PCs (2*circle_idx, 2*circle_idx+1) and compute Q_clock & Q_pizza FVE."""
    m_cpu = copy.deepcopy(model).cpu()
    m_cpu.eval()

    we = m_cpu.embed.W_E.detach().numpy().T  # (d_vocab, d_model)
    n_comp = min(20, we.shape[0], we.shape[1])
    pca = PCA(n_components=n_comp)
    we2 = pca.fit_transform(we)

    x_pc = 2 * circle_idx
    y_pc = 2 * circle_idx + 1
    wk = _dominant_freq(we2[:, x_pc], modulus)

    mask = np.zeros_like(we2)
    mask[:, x_pc] = we2[:, x_pc]
    mask[:, y_pc] = we2[:, y_pc]
    m_cpu.embed.W_E.data = torch.tensor(pca.inverse_transform(mask).T, dtype=m_cpu.embed.W_E.dtype)

    pairs = torch.tensor([[a, b] for a in range(modulus) for b in range(modulus)], dtype=torch.long)
    logits = m_cpu(pairs)[:, -1, :modulus].numpy().reshape(modulus, modulus, modulus)

    idx = np.arange(modulus, dtype=np.float64)
    i = idx[:, None, None]
    j = idx[None, :, None]
    k = idx[None, None, :]

    oa = np.cos(wk * (i + j - k))

    sx = np.cos(wk * i) + np.cos(wk * j)
    sy = np.sin(wk * i) + np.sin(wk * j)
    ck = np.cos(wk * k / 2.0)
    sk = np.sin(wk * k / 2.0)
    ob = np.abs(ck * sx + sk * sy) - np.abs(-sk * sx + ck * sy)

    def _z(arr: np.ndarray) -> np.ndarray:
        std = np.std(arr)
        return ((arr - np.mean(arr)) / std).ravel() if std > 0 else arr.ravel()

    ou_z = _z(logits)
    fve_clock = float(explained_variance_score(ou_z, _z(oa)))
    fve_pizza = float(explained_variance_score(ou_z, _z(ob)))
    return {
        "fve_clock": fve_clock,
        "fve_pizza": fve_pizza,
        "wk": wk,
    }
