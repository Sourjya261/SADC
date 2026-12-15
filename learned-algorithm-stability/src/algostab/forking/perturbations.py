"""Controlled parameter perturbations with isolated RNG and per-tensor diagnostics."""

from __future__ import annotations

from typing import Any

import torch


def apply_weight_perturbation(
    model: torch.nn.Module,
    alpha: float,
    perturbation_seed: int,
    mode: str = "global",
) -> dict[str, Any]:
    """Perturb model weights in-place.

    mode='global': theta' = theta + alpha * ||theta||_2 * eps / ||eps||_2
    mode='tensor_wise': each parameter tensor p is perturbed by alpha * ||p||_2 * eps_p / ||eps_p||_2

    Uses an isolated CPU torch.Generator so the global RNG state is never mutated.
    Returns global and per-parameter-tensor relative perturbation diagnostics.
    """
    if mode not in ("global", "tensor_wise"):
        raise ValueError(f"Unsupported perturbation mode: {mode}")
    params = [p for p in model.parameters() if p.requires_grad]
    named_params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]

    with torch.no_grad():
        theta_norm_sq = sum(float(torch.sum(p.detach().float() ** 2).item()) for p in params)
        theta_norm = theta_norm_sq ** 0.5

        if alpha == 0.0 or theta_norm == 0.0:
            per_param = {
                name: {"param_norm": float(p.detach().float().norm().item()), "delta_norm": 0.0, "relative_change": 0.0}
                for name, p in named_params
            }
            return {
                "alpha": float(alpha),
                "mode": mode,
                "perturbation_seed": int(perturbation_seed),
                "theta_norm": theta_norm,
                "delta_norm": 0.0,
                "actual_relative_norm": 0.0,
                "per_param": per_param,
            }

        gen = torch.Generator(device="cpu").manual_seed(int(perturbation_seed))
        eps_list = [
            torch.randn(p.shape, generator=gen, dtype=torch.float32, device="cpu")
            for p in params
        ]
        eps_norm = sum(float(torch.sum(e ** 2).item()) for e in eps_list) ** 0.5
        global_scale = (float(alpha) * theta_norm) / eps_norm

        per_param: dict[str, dict[str, float]] = {}
        delta_norm_sq = 0.0
        for (name, p), eps in zip(named_params, eps_list):
            p_norm = float(p.detach().float().norm().item())
            if mode == "tensor_wise":
                e_norm = float(eps.norm().item())
                t_scale = (float(alpha) * p_norm / e_norm) if e_norm > 0.0 else 0.0
                delta = (eps * t_scale).to(device=p.device, dtype=p.dtype)
            else:
                delta = (eps * global_scale).to(device=p.device, dtype=p.dtype)
            d_norm = float(delta.detach().float().norm().item())
            delta_norm_sq += d_norm ** 2
            p.add_(delta)
            per_param[name] = {
                "param_norm": p_norm,
                "delta_norm": d_norm,
                "relative_change": (d_norm / p_norm) if p_norm > 0.0 else 0.0,
            }

        delta_norm = delta_norm_sq ** 0.5
        return {
            "alpha": float(alpha),
            "mode": mode,
            "perturbation_seed": int(perturbation_seed),
            "theta_norm": theta_norm,
            "delta_norm": delta_norm,
            "actual_relative_norm": (delta_norm / theta_norm) if theta_norm > 0.0 else 0.0,
            "per_param": per_param,
        }
