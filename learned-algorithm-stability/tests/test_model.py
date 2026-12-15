import torch

from algostab.models import build_model


def test_model_forward_and_forward_h():
    cfg = {"n_layers": 1, "n_heads": 4, "d_model": 32, "act_fn": "ReLU", "attn_coeff": 0.5}
    model = build_model(cfg, d_vocab=11, n_ctx=2)
    x = torch.tensor([[1, 2], [3, 4]], dtype=torch.long)
    out = model(x)
    assert out.shape == (2, 2, 11)

    emb, out_h = model.forward_h(x)
    assert emb.shape == (2, 2, 32)
    assert torch.allclose(out, out_h)
    assert model.parameters_norm() > 0.0
