import numpy as np
import pytest
import torch
import torch.nn.functional as F

from limiar.config import CONFIGS, RELATIVE_GAP
from limiar.training.losses import ClassWeights, MultiAgeLoss, alpha_eq6, focal_loss, gap_mask


@pytest.mark.parametrize("T,gap", sorted(RELATIVE_GAP.items()))
def test_gap_boundaries(T, gap):
    lo, hi = T + gap[0], T + gap[1]
    ages = torch.arange(0, 40)
    valid = gap_mask(ages, T, gap)
    assert valid[lo - 1] and not valid[lo]  # último incluído abaixo / primeiro excluído
    assert not valid[hi - 1] and valid[hi]  # último excluído / primeiro incluído acima
    assert int((~valid).sum()) == hi - lo


def test_paper_gap_for_18_excludes_15_to_20():
    ages = torch.arange(10, 26)
    excluded = ages[~gap_mask(ages, 18, RELATIVE_GAP[18])].tolist()
    assert excluded == [15, 16, 17, 18, 19, 20]


def test_no_gap_keeps_everything():
    assert gap_mask(torch.arange(50), 18, None).all()


def test_focal_gamma0_unit_weights_equals_bce():
    torch.manual_seed(0)
    logits, y = torch.randn(100) * 3, (torch.rand(100) > 0.5).float()
    torch.testing.assert_close(
        focal_loss(logits, y), F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    )


def test_focal_is_finite_for_extreme_logits():
    out = focal_loss(torch.tensor([-200.0, 200.0]), torch.tensor([1.0, 0.0]), gamma=2.0)
    assert torch.isfinite(out).all()


def test_alpha_eq6_weights_minority_up():
    ages = np.array([10] * 10 + [30] * 90)  # positivos (menores de 18) são minoria
    w = alpha_eq6(ages, 18, None)
    assert w.pos == pytest.approx(3.0) and w.neg == pytest.approx(1 / 3)
    assert alpha_eq6(np.array([30, 40]), 18, None) == ClassWeights()


def test_head_loss_without_valid_items_is_zero_not_nan():
    loss = MultiAgeLoss(CONFIGS["F"])
    ages = torch.tensor([16, 17, 18, 19])  # todos no gap da cabeça 18
    parts = loss(torch.randn(4, 102), torch.randn(4, 4), ages)
    assert parts.heads[18].item() == 0.0 and torch.isfinite(parts.total)


def test_age_target_is_clamped_to_101():
    loss = MultiAgeLoss(CONFIGS["m0"])
    parts = loss(torch.randn(2, 102), torch.zeros(2, 0), torch.tensor([110, 5]))
    assert torch.isfinite(parts.total)


@pytest.mark.parametrize("T", sorted(RELATIVE_GAP))
def test_gap_table_equals_authors_formula(T):
    """ADR 0012: o código dos autores exclui a idade a quando |ln((a + 0,5)/T)| < 0,1659."""
    import math

    ages = torch.arange(0, 102)
    authors = torch.tensor([abs(math.log((a + 0.5) / T)) - 0.1659 > 0 for a in range(102)])
    assert torch.equal(gap_mask(ages, T, RELATIVE_GAP[T]), authors)


@pytest.mark.parametrize("name", ["F", "F-sem-gap", "F-focal", "F6", "m0"])
def test_vectorized_loss_equals_per_head_reference(name):
    """A loss vetorizada dá o mesmo que a referência cabeça a cabeça (gap_mask + focal_loss)."""
    torch.manual_seed(0)
    cfg = CONFIGS[name]
    ages = torch.randint(0, 90, (300,))
    loss = MultiAgeLoss(cfg, train_ages=ages.numpy())
    age_logits, minor_logits = torch.randn(300, 102), torch.randn(300, len(cfg.heads)) * 3
    parts = loss(age_logits, minor_logits, ages)
    ref_total = F.cross_entropy(age_logits, ages)
    for j, T in enumerate(cfg.heads):
        valid = gap_mask(ages, T, cfg.gap_for(T))
        ref = focal_loss(minor_logits[valid, j], (ages[valid] < T).float(), loss.gamma, loss.weights[T]).mean()
        torch.testing.assert_close(parts.heads[T], ref)
        ref_total = ref_total + ref
    torch.testing.assert_close(parts.total, ref_total)
