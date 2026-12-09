import numpy as np
import pytest

from limiar.evaluation.operating_point import age_rule_score, decide, threshold_for_recall


def test_exact_recall_099():
    scores = np.arange(1, 101) / 100  # 100 positivos: 0.01 .. 1.00
    t = threshold_for_recall(scores, np.ones(100, bool))
    assert t == pytest.approx(0.02)
    assert decide(scores, t).mean() == pytest.approx(0.99)


def test_is_largest_threshold_with_target_recall():
    rng = np.random.default_rng(0)
    s, y = rng.random(500), rng.random(500) < 0.3
    t = threshold_for_recall(s, y)
    assert decide(s[y], t).mean() >= 0.99
    higher = np.min(s[y][s[y] > t])
    assert decide(s[y], higher).mean() < 0.99


def test_small_n_pos_and_ties():
    assert threshold_for_recall(np.array([0.9, 0.5, 0.7, 0.1]), np.array([1, 1, 1, 0], bool)) == pytest.approx(0.5)
    tied = np.array([0.4] * 10)
    assert decide(tied, threshold_for_recall(tied, np.ones(10, bool))).all()


def test_threshold_is_float32_consistent_with_db():
    s = np.array([0.29999999], dtype=np.float64)
    t = threshold_for_recall(s, np.array([True]))
    assert t == float(np.float32(0.29999999)) and decide(s, t).all()


def test_no_positives_raises():
    with pytest.raises(ValueError):
        threshold_for_recall(np.array([0.1]), np.array([False]))


def test_age_rule_younger_scores_higher():
    assert (np.diff(age_rule_score(np.array([5.0, 10.0, 30.0]))) < 0).all()
