"""Deterministic fixed dataset splits with cryptographic provenance hashing."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from algostab.data.modular_addition import ModularAdditionDataset
from algostab.utils.hashing import hash_tensor


@dataclass(frozen=True)
class FixedDatasetSplit:
    """Frozen train/test split for modular addition."""

    dataset: ModularAdditionDataset
    train_indices: torch.Tensor
    test_indices: torch.Tensor
    split_seed: int
    train_fraction: float
    dataset_hash: str

    @property
    def x_train(self) -> torch.Tensor:
        return self.dataset.inputs[self.train_indices]

    @property
    def y_train(self) -> torch.Tensor:
        return self.dataset.outputs[self.train_indices]

    @property
    def x_test(self) -> torch.Tensor:
        return self.dataset.inputs[self.test_indices]

    @property
    def y_test(self) -> torch.Tensor:
        return self.dataset.outputs[self.test_indices]

    def metadata(self) -> dict[str, object]:
        return {
            "modulus": self.dataset.modulus,
            "diff_vocab": self.dataset.diff_vocab,
            "eqn_sign": self.dataset.eqn_sign,
            "vocab": self.dataset.vocab,
            "n_ctx": self.dataset.dim,
            "train_fraction": self.train_fraction,
            "split_seed": self.split_seed,
            "train_size": int(len(self.train_indices)),
            "test_size": int(len(self.test_indices)),
            "dataset_hash": self.dataset_hash,
        }


def create_fixed_splits(
    modulus: int = 59,
    train_fraction: float = 0.8,
    split_seed: int = 0,
    diff_vocab: bool = False,
    eqn_sign: bool = False,
) -> FixedDatasetSplit:
    """Create a deterministic, frozen train/test split."""
    dataset = ModularAdditionDataset(
        modulus=modulus,
        diff_vocab=diff_vocab,
        eqn_sign=eqn_sign,
    )
    gen = torch.Generator().manual_seed(split_seed)
    perm = torch.randperm(len(dataset), generator=gen)
    train_size = int(train_fraction * len(dataset))
    train_indices = perm[:train_size].clone()
    test_indices = perm[train_size:].clone()

    combined_hash = hash_tensor(
        torch.cat([dataset.inputs.flatten(), dataset.outputs, train_indices, test_indices])
    )
    return FixedDatasetSplit(
        dataset=dataset,
        train_indices=train_indices,
        test_indices=test_indices,
        split_seed=split_seed,
        train_fraction=train_fraction,
        dataset_hash=combined_hash,
    )
