import numpy as np
import pytest

from limiar.bootstrap.splits import assign_splits
from limiar.data.synthetic import sample_ages
from limiar.training.sampling import age_bins


@pytest.fixture(scope="module")
def population():
    ages = sample_ages(20_000, np.random.default_rng(3))
    ids = np.array([f"utkface:{i:06d}" for i in range(len(ages))])
    return ids, ages


def test_fractions_per_bin(population):
    ids, ages = population
    split, _ = assign_splits(ids, ages)
    bins = age_bins(ages)
    for b in np.unique(bins):
        m = bins == b
        if m.sum() < 20:
            continue
        for name, frac in (("train", 0.7), ("val", 0.1), ("test", 0.1), ("stream", 0.1)):
            assert abs(np.mean(split[m] == name) - frac) <= 0.01 + 1 / m.sum(), (b, name)


def test_deterministic_and_order_independent(population):
    ids, ages = population
    s1, f1 = assign_splits(ids, ages)
    perm = np.random.default_rng(9).permutation(len(ids))
    s2, f2 = assign_splits(ids[perm], ages[perm])
    assert dict(zip(ids, s1)) == dict(zip(ids[perm], s2))
    assert dict(zip(ids, f1)) == dict(zip(ids[perm], f2))


def test_folds_only_in_train_and_balanced(population):
    ids, ages = population
    split, fold = assign_splits(ids, ages)
    assert (fold[split != "train"] == -1).all()
    assert set(np.unique(fold[split == "train"])) == set(range(5))
    bins = age_bins(ages)
    for b in np.unique(bins):
        sizes = np.bincount(fold[(split == "train") & (bins == b)], minlength=5)
        assert sizes.max() - sizes.min() <= 1


def test_duplicate_ids_rejected():
    with pytest.raises(ValueError):
        assign_splits(["a", "a"], np.array([1, 2]))
