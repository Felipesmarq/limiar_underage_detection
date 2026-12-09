import numpy as np
import torch

from limiar.config import N_AGE_CLASSES
from limiar.models.multitask import MultiAgeNet, WeightSharingTrunk, expected_age, predict


def test_shapes_ind_and_ws():
    z = torch.randn(5, 512)
    for trunk in ("ind", "ws"):
        age, minor = MultiAgeNet(trunk=trunk, heads=(12, 18))(z)
        assert age.shape == (5, N_AGE_CLASSES) and minor.shape == (5, 2)
    age, minor = MultiAgeNet(heads=())(z)
    assert minor.shape == (5, 0)


def test_ws_shares_a_single_matrix_and_ind_has_bottleneck():
    ws = MultiAgeNet(trunk="ws").trunk
    assert isinstance(ws, WeightSharingTrunk)
    assert sum(p.numel() for p in ws.parameters()) == 512 * 512 + 512
    ind = MultiAgeNet(trunk="ind", hidden=256).trunk
    assert sum(p.numel() for p in ind.parameters()) == (512 * 256 + 256) + (256 * 512 + 512)


def test_expected_age_of_peaked_distribution():
    logits = torch.full((2, N_AGE_CLASSES), -1e4)
    logits[0, 7] = 0
    logits[1, 40] = 0
    torch.testing.assert_close(expected_age(logits), torch.tensor([7.0, 40.0]))


def test_age_only_model_gives_cumulative_monotone_probabilities():
    torch.manual_seed(0)
    p = predict(MultiAgeNet(heads=()), np.random.randn(20, 512).astype(np.float32), heads=(12, 15, 18, 21))
    stacked = np.stack([p.minor_prob[T] for T in (12, 15, 18, 21)])
    assert (np.diff(stacked, axis=0) >= 0).all() and stacked.max() <= 1 + 1e-6


def test_median_age():
    from limiar.models.multitask import median_age

    logits = torch.full((2, N_AGE_CLASSES), -1e4)
    logits[0, [10, 11, 50]] = 0  # 1/3 em cada: mediana 11
    logits[1, 30] = 0
    torch.testing.assert_close(median_age(logits), torch.tensor([11.0, 30.0]))
