import torch

from algostab.forking import apply_weight_perturbation
from algostab.models import build_model
from algostab.utils import capture_rng_state, set_seed


def test_perturbation_scale_and_rng_isolation():
    cfg = {"n_layers": 1, "n_heads": 2, "d_model": 16, "act_fn": "ReLU", "attn_coeff": 0.5}
    set_seed(42)
    model = build_model(cfg, d_vocab=11, n_ctx=2)

    rng_before = capture_rng_state()
    info_zero = apply_weight_perturbation(model, alpha=0.0, perturbation_seed=123)
    assert info_zero["delta_norm"] == 0.0
    assert info_zero["actual_relative_norm"] == 0.0

    info = apply_weight_perturbation(model, alpha=1e-3, perturbation_seed=123)
    rng_after = capture_rng_state()

    assert abs(info["actual_relative_norm"] - 1e-3) < 1e-6
    assert len(info["per_param"]) > 0
    # Global torch RNG must not be touched by isolated perturbation generator
    assert torch.equal(rng_before["torch_cpu"], rng_after["torch_cpu"])
