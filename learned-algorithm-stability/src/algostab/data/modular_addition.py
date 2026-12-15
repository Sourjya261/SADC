"""Modular addition dataset matching the Clock and Pizza reference implementation."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset


class ModularAdditionDataset(Dataset):
    """Full (a, b) -> (a + b) mod p dataset with optional diff_vocab and eqn_sign."""

    def __init__(
        self,
        modulus: int = 59,
        diff_vocab: bool = False,
        eqn_sign: bool = False,
    ) -> None:
        self.modulus = modulus
        self.diff_vocab = diff_vocab
        self.eqn_sign = eqn_sign
        self.dim = 2
        self.vocab = modulus * (2 if diff_vocab else 1)
        if eqn_sign:
            self.vocab += 1
            self.dim += 1

        inputs: list[list[int]] = []
        outputs: list[int] = []
        for idx in range(modulus * modulus):
            a, b = np.unravel_index(idx, (modulus, modulus))
            seq = [int(a), int(b) + (modulus if diff_vocab else 0)]
            if eqn_sign:
                seq.append(self.vocab - 1)
            inputs.append(seq)
            outputs.append(int((a + b) % modulus))

        self.inputs = torch.tensor(inputs, dtype=torch.long)
        self.outputs = torch.tensor(outputs, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.outputs)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.inputs[idx], self.outputs[idx]
