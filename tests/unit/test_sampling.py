import numpy as np

from limiar.training.sampling import N_AGE_BINS, age_bins, balanced_weights, epoch_indices


def test_bin_edges():
    assert age_bins(np.array([0, 3, 4, 41, 42, 49, 50, 116])).tolist() == [0, 0, 1, 9, 10, 10, 11, 11]
    assert N_AGE_BINS == 12


def test_each_bin_equally_likely():
    rng = np.random.default_rng(0)
    ages = np.concatenate([rng.integers(0, 4, 5000), rng.integers(4, 90, 20000)])
    idx = epoch_indices(len(ages), np.random.default_rng(1), balanced_weights(ages))
    idx = np.concatenate([idx] + [epoch_indices(len(ages), np.random.default_rng(s), balanced_weights(ages)) for s in (2, 3, 4)])
    freq = np.bincount(age_bins(ages[idx]), minlength=N_AGE_BINS) / len(idx)
    assert np.all(np.abs(freq - 1 / 12) < 0.01)


def test_same_seed_same_sequence():
    w = balanced_weights(np.arange(100) % 70)
    a = epoch_indices(100, np.random.default_rng(42), w)
    b = epoch_indices(100, np.random.default_rng(42), w)
    assert (a == b).all()
    assert sorted(epoch_indices(10, np.random.default_rng(0))) == list(range(10))
