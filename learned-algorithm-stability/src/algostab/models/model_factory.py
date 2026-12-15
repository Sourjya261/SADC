"""Model factory for Clock and Pizza reference configurations."""

from __future__ import annotations

from typing import Any, Mapping

from algostab.models.clock_pizza_model import Transformer


def build_model(config: Mapping[str, Any], d_vocab: int, n_ctx: int) -> Transformer:
    """Instantiate a Transformer from a model configuration mapping."""
    d_model = int(config.get("d_model", 128))
    num_heads = int(config.get("n_heads", 4))
    d_head = int(config.get("d_head", d_model // num_heads))
    return Transformer(
        num_layers=int(config.get("n_layers", 1)),
        d_vocab=d_vocab,
        d_model=d_model,
        d_head=d_head,
        num_heads=num_heads,
        n_ctx=n_ctx,
        act_type=str(config.get("act_fn", "ReLU")),
        attn_coeff=float(config.get("attn_coeff", 0.7)),
    )
