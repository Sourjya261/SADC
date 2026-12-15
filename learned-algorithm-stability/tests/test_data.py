from algostab.data import ModularAdditionDataset, create_fixed_splits


def test_modular_addition_dataset():
    ds = ModularAdditionDataset(modulus=11)
    assert len(ds) == 121
    assert ds.vocab == 11
    assert ds.dim == 2
    x, y = ds[11 * 7 + 8]
    assert x.tolist() == [7, 8]
    assert int(y.item()) == (7 + 8) % 11


def test_fixed_splits_deterministic():
    s1 = create_fixed_splits(modulus=17, train_fraction=0.8, split_seed=123)
    s2 = create_fixed_splits(modulus=17, train_fraction=0.8, split_seed=123)
    s3 = create_fixed_splits(modulus=17, train_fraction=0.8, split_seed=456)
    assert s1.dataset_hash == s2.dataset_hash
    assert s1.dataset_hash != s3.dataset_hash
    assert len(s1.train_indices) + len(s1.test_indices) == 17 * 17
