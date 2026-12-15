"""Clock and Pizza diagnostic metrics from eval-main.ipynb (Zhong et al., 2023)."""

from __future__ import annotations

import math
import random

import numpy as np
import torch
from sklearn.decomposition import PCA


def compute_distance_irrelevance(
    model: torch.nn.Module,
    modulus: int,
    diff_vocab: bool = False,
    eqn_sign: bool = False,
) -> float:
    """Compute distance irrelevance on CPU over all (a, b) pairs."""
    model_device = next(model.parameters()).device
    d_vocab = modulus * (2 if diff_vocab else 1) + (1 if eqn_sign else 0)
    pairs = []
    inputs = []
    targets = []
    for a in range(modulus):
        for b in range(modulus):
            pairs.append((a, b))
            seq = [a, b + (modulus if diff_vocab else 0)]
            if eqn_sign:
                seq.append(d_vocab - 1)
            inputs.append(seq)
            targets.append((a + b) % modulus)

    x_t = torch.tensor(inputs, dtype=torch.long, device=model_device)
    y_t = torch.tensor(targets, dtype=torch.long, device=model_device)

    was_training = model.training
    model.eval()
    with torch.inference_mode():
        logits = model(x_t)[:, -1, :]
        correct_logits = logits[torch.arange(len(x_t), device=model_device), y_t].cpu().numpy()
    if was_training:
        model.train()

    oo = np.zeros((modulus, modulus), dtype=np.float64)
    for val, (a, b) in zip(correct_logits, pairs):
        oo[(a + b) % modulus, (a - b) % modulus] = float(val)

    denom = float(np.std(oo.flatten()))
    if denom == 0.0:
        return 0.0
    return float(np.mean(np.std(oo, axis=0)) / denom)


def compute_gradient_symmetricity(
    model: torch.nn.Module,
    modulus: int,
    diff_vocab: bool = False,
    eqn_sign: bool = False,
    num_samples: int = 100,
    seed: int = 42,
) -> float:
    """Compute gradient symmetricity (cosine similarity of input-position grads)."""
    orig_device = next(model.parameters()).device
    model_cpu = model.to("cpu")
    was_training = model_cpu.training
    model_cpu.eval()

    d_vocab = modulus * (2 if diff_vocab else 1) + (1 if eqn_sign else 0)
    triples = [(a, b, c) for a in range(modulus) for b in range(modulus) for c in range(modulus)]
    random.Random(seed).shuffle(triples)
    triples = triples[:num_samples]

    total = 0.0
    for a, b, c in triples:
        seq = [a, b + (modulus if diff_vocab else 0)]
        if eqn_sign:
            seq.append(d_vocab - 1)
        x = torch.tensor([seq], dtype=torch.long)
        t, out = model_cpu.forward_h(x)
        model_cpu.zero_grad()
        t.retain_grad()
        out[0, -1, c].backward()
        tg = t.grad[0].detach().numpy()
        n0 = float(np.sqrt(np.sum(tg[0] ** 2)))
        n1 = float(np.sqrt(np.sum(tg[1] ** 2)))
        if n0 > 0.0 and n1 > 0.0:
            total += float(np.sum(tg[0] * tg[1]) / (n0 * n1))

    model_cpu.zero_grad()
    if was_training:
        model_cpu.train()
    model.to(orig_device)
    return float(total / len(triples))


def compute_circularity(
    model: torch.nn.Module,
    modulus: int,
    first_k: int = 4,
) -> float:
    """Compute circularity of the top-k embedding principal components."""
    we = model.embed.W_E.detach().cpu().numpy().T[:modulus]
    n_comp = min(20, we.shape[0], we.shape[1])
    we2 = PCA(n_components=n_comp).fit_transform(we)

    rst = 0.0
    k = min(first_k, we2.shape[1])
    for ix in range(k):
        vs = we2[:, ix].copy()
        norm = float(np.sqrt(np.sum(vs * vs)))
        if norm == 0.0:
            continue
        vs = vs / norm / math.sqrt(modulus)
        best = 0.0
        for step in range(1, modulus):
            vv = [vs[t * step % modulus] for t in range(modulus)]
            sa = sum(
                vv[t] * (math.cos(2 * math.pi * t / modulus) + 1j * math.sin(2 * math.pi * t / modulus))
                for t in range(modulus)
            )
            best = max(best, abs(sa) ** 2 * 2)
        rst += max(min(best, 1.0), 0.0)
    return float(rst / k) if k > 0 else 0.0


def compute_clock_pizza_metrics(
    model: torch.nn.Module,
    modulus: int,
    diff_vocab: bool = False,
    eqn_sign: bool = False,
) -> dict[str, float]:
    """Compute distance_irrelevance, gradient_symmetricity, and circularity."""
    return {
        "distance_irrelevance": compute_distance_irrelevance(model, modulus, diff_vocab, eqn_sign),
        "gradient_symmetricity": compute_gradient_symmetricity(model, modulus, diff_vocab, eqn_sign),
        "circularity": compute_circularity(model, modulus),
    }
