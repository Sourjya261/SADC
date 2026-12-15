"""Original one-layer (and N-layer) Transformer from The Clock and the Pizza.

Adapted directly from fjzzq2002/pizza (MIT License) without modifying
parameter shapes, initialization scales, or forward/hook semantics.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class HookPoint(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fwd_hooks: list = []
        self.bwd_hooks: list = []
        self.name: str = ""

    def give_name(self, name: str) -> None:
        self.name = name

    def add_hook(self, hook, dir: str = "fwd") -> None:
        def full_hook(module, module_input, module_output):
            return hook(module_output, name=self.name)

        if dir == "fwd":
            self.fwd_hooks.append(self.register_forward_hook(full_hook))
        elif dir == "bwd":
            self.bwd_hooks.append(self.register_backward_hook(full_hook))
        else:
            raise ValueError(f"Invalid direction {dir}")

    def remove_hooks(self, dir: str = "fwd") -> None:
        if dir in ("fwd", "both"):
            for hook in self.fwd_hooks:
                hook.remove()
            self.fwd_hooks = []
        if dir in ("bwd", "both"):
            for hook in self.bwd_hooks:
                hook.remove()
            self.bwd_hooks = []
        if dir not in ("fwd", "bwd", "both"):
            raise ValueError(f"Invalid direction {dir}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class Embed(nn.Module):
    def __init__(self, d_vocab: int, d_model: int) -> None:
        super().__init__()
        self.W_E = nn.Parameter(torch.randn(d_model, d_vocab) / np.sqrt(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.einsum("dbp -> bpd", self.W_E[:, x])


class Unembed(nn.Module):
    def __init__(self, d_vocab: int, d_model: int) -> None:
        super().__init__()
        self.W_U = nn.Parameter(torch.randn(d_model, d_vocab) / np.sqrt(d_vocab))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.W_U


class PosEmbed(nn.Module):
    def __init__(self, max_ctx: int, d_model: int) -> None:
        super().__init__()
        self.W_pos = nn.Parameter(torch.randn(max_ctx, d_model) / np.sqrt(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.W_pos[: x.shape[-2]]


class Attention(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_head: int,
        n_ctx: int,
        attn_coeff: float,
    ) -> None:
        super().__init__()
        self.W_K = nn.Parameter(torch.randn(num_heads, d_head, d_model) / np.sqrt(d_model))
        self.W_Q = nn.Parameter(torch.randn(num_heads, d_head, d_model) / np.sqrt(d_model))
        self.W_V = nn.Parameter(torch.randn(num_heads, d_head, d_model) / np.sqrt(d_model))
        self.W_O = nn.Parameter(torch.randn(d_model, d_head * num_heads) / np.sqrt(d_model))
        self.attn_coeff = attn_coeff
        self.register_buffer("mask", torch.tril(torch.ones((n_ctx, n_ctx))))
        self.d_head = d_head
        self.hook_k = HookPoint()
        self.hook_q = HookPoint()
        self.hook_v = HookPoint()
        self.hook_z = HookPoint()
        self.hook_attn = HookPoint()
        self.hook_attn_pre = HookPoint()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        k = self.hook_k(torch.einsum("ihd,bpd->biph", self.W_K, x))
        q = self.hook_q(torch.einsum("ihd,bpd->biph", self.W_Q, x))
        v = self.hook_v(torch.einsum("ihd,bpd->biph", self.W_V, x))
        attn_scores_pre = torch.einsum("biph,biqh->biqp", k, q)
        normalized = self.hook_attn_pre(attn_scores_pre / np.sqrt(self.d_head))
        normalized = F.softmax(normalized, dim=-1)
        attn_matrix = self.hook_attn(
            normalized * self.attn_coeff + (1 - self.attn_coeff)
        )
        z = self.hook_z(torch.einsum("biph,biqp->biqh", v, attn_matrix))
        z_flat = z.permute(0, 2, 1, 3).reshape(z.shape[0], z.shape[2], -1)
        return torch.einsum("df,bqf->bqd", self.W_O, z_flat)


class MLP(nn.Module):
    def __init__(self, d_model: int, d_mlp: int, act_type: str) -> None:
        super().__init__()
        self.W_in = nn.Parameter(torch.randn(d_mlp, d_model) / np.sqrt(d_mlp))
        self.b_in = nn.Parameter(torch.zeros(d_mlp))
        self.W_out = nn.Parameter(torch.randn(d_model, d_mlp) / np.sqrt(d_model))
        self.b_out = nn.Parameter(torch.zeros(d_model))
        self.act_type = act_type
        self.hook_pre = HookPoint()
        self.hook_post = HookPoint()
        if act_type not in ("ReLU", "GeLU", "Tanh"):
            raise ValueError(f"Unsupported activation {act_type}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.hook_pre(torch.einsum("md,bpd->bpm", self.W_in, x) + self.b_in)
        if self.act_type == "ReLU":
            x = F.relu(x)
        elif self.act_type == "GeLU":
            x = F.gelu(x)
        elif self.act_type == "Tanh":
            x = F.tanh(x)
        x = self.hook_post(x)
        return torch.einsum("dm,bpm->bpd", self.W_out, x) + self.b_out


class TransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_head: int,
        num_heads: int,
        n_ctx: int,
        act_type: str,
        attn_coeff: float,
    ) -> None:
        super().__init__()
        self.attn = Attention(d_model, num_heads, d_head, n_ctx, attn_coeff=attn_coeff)
        self.mlp = MLP(d_model, d_model * 4, act_type)
        self.hook_attn_out = HookPoint()
        self.hook_mlp_out = HookPoint()
        self.hook_resid_pre = HookPoint()
        self.hook_resid_mid = HookPoint()
        self.hook_resid_post = HookPoint()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.hook_resid_mid(x + self.hook_attn_out(self.attn(self.hook_resid_pre(x))))
        x = self.hook_resid_post(x + self.hook_mlp_out(self.mlp(x)))
        return x


class Transformer(nn.Module):
    def __init__(
        self,
        num_layers: int,
        d_vocab: int,
        d_model: int,
        d_head: int,
        num_heads: int,
        n_ctx: int,
        act_type: str,
        attn_coeff: float,
        use_cache: bool = False,
        use_ln: bool = True,
    ) -> None:
        super().__init__()
        assert 0 <= attn_coeff <= 1
        self.cache: dict[str, torch.Tensor] = {}
        self.use_cache = use_cache
        self.use_ln = use_ln

        self.embed = Embed(d_vocab, d_model)
        self.pos_embed = PosEmbed(n_ctx, d_model)
        self.unembed = Unembed(d_vocab, d_model)
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(d_model, d_head, num_heads, n_ctx, act_type, attn_coeff)
                for _ in range(num_layers)
            ]
        )
        for name, module in self.named_modules():
            if isinstance(module, HookPoint):
                module.give_name(name)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.embed(x)
        x = self.pos_embed(x)
        for blk in self.blocks:
            x = blk(x)
        return self.unembed(x)

    def forward_h(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass also returning post-embedding tensor for gradient symmetricity."""
        x = self.embed(x)
        tmp = x
        x = self.pos_embed(x)
        for blk in self.blocks:
            x = blk(x)
        x = self.unembed(x)
        return tmp, x

    def hook_points(self) -> list[HookPoint]:
        return [m for _, m in self.named_modules() if isinstance(m, HookPoint)]

    def remove_all_hooks(self) -> None:
        for hp in self.hook_points():
            hp.remove_hooks("both")

    def cache_all(self, cache: dict[str, torch.Tensor], incl_bwd: bool = False) -> None:
        def save_hook(tensor, name):
            cache[name] = tensor.detach()

        def save_hook_back(tensor, name):
            cache[name + "_grad"] = tensor[0].detach()

        for hp in self.hook_points():
            hp.add_hook(save_hook, "fwd")
            if incl_bwd:
                hp.add_hook(save_hook_back, "bwd")

    def parameters_norm(self) -> float:
        return sum(torch.sum(p * p).item() for p in self.parameters()) ** 0.5
