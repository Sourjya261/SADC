"""Algorithmic stability metrics S_alg and continuous fingerprint distance D_alg."""

from __future__ import annotations

from typing import Mapping

import numpy as np


FINGERPRINT_KEYS = (
    "distance_irrelevance",
    "gradient_symmetricity",
    "circularity",
    "fourier_top1_ratio",
    "fourier_topk_ratio",
)


def compute_algorithm_distance(
    fp_branch: Mapping[str, float],
    fp_parent: Mapping[str, float],
    keys: tuple[str, ...] = FINGERPRINT_KEYS,
) -> float:
    """Compute Euclidean distance D_alg between two continuous fingerprints."""
    v_b = np.array([float(fp_branch[k]) for k in keys], dtype=np.float64)
    v_p = np.array([float(fp_parent[k]) for k in keys], dtype=np.float64)
    return float(np.linalg.norm(v_b - v_p))


def compute_branch_vs_parent_stability(
    fp_branch: Mapping[str, float],
    fp_parent: Mapping[str, float],
    label_branch: str,
    label_parent: str,
) -> dict[str, float | bool]:
    """Compute class agreement and continuous distance between branch and parent."""
    d_alg = compute_algorithm_distance(fp_branch, fp_parent)
    return {
        "algorithm_distance": d_alg,
        "algorithm_class_match": bool(label_branch == label_parent),
        "delta_dist_irrel": abs(float(fp_branch["distance_irrelevance"]) - float(fp_parent["distance_irrelevance"])),
        "delta_grad_sym": abs(float(fp_branch["gradient_symmetricity"]) - float(fp_parent["gradient_symmetricity"])),
        "delta_circularity": abs(float(fp_branch["circularity"]) - float(fp_parent["circularity"])),
    }
