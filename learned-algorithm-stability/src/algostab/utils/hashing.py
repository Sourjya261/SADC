"""Deterministic SHA-256 hashing utilities for configs, tensors, and state dicts."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping

import torch


def hash_tensor(tensor: torch.Tensor) -> str:
    """Compute SHA-256 hex digest of a tensor's shape, dtype, and raw bytes."""
    cpu_t = tensor.detach().cpu().contiguous()
    h = hashlib.sha256()
    h.update(str(tuple(cpu_t.shape)).encode("utf-8"))
    h.update(str(cpu_t.dtype).encode("utf-8"))
    h.update(cpu_t.numpy().tobytes())
    return h.hexdigest()


def hash_state_dict(state_dict: Mapping[str, Any]) -> str:
    """Compute a deterministic SHA-256 hex digest over a PyTorch state dict."""
    h = hashlib.sha256()
    for key in sorted(state_dict.keys()):
        h.update(str(key).encode("utf-8"))
        val = state_dict[key]
        if isinstance(val, torch.Tensor):
            h.update(hash_tensor(val).encode("utf-8"))
        elif isinstance(val, dict):
            h.update(hash_state_dict(val).encode("utf-8"))
        else:
            h.update(json.dumps(val, sort_keys=True, default=str).encode("utf-8"))
    return h.hexdigest()


def hash_config(config: Mapping[str, Any]) -> str:
    """Compute a deterministic SHA-256 hex digest of a JSON-serializable config."""
    encoded = json.dumps(config, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
