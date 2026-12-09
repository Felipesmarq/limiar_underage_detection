import numpy as np
import pytest
from sklearn.metrics import fbeta_score, precision_score, recall_score

from limiar.evaluation.metrics import age_metrics, decision_metrics, fbeta, head_metrics


def test_decision_metrics_match_sklearn():
    rng = np.random.default_rng(0)
    y, p = rng.random(300) < 0.3, rng.random(300) < 0.4
    m = decision_metrics(y, p)
    assert m["f2"] == pytest.approx(fbeta_score(y, p, beta=2))
    assert m["precision"] == pytest.approx(precision_score(y, p))
    assert m["recall"] == pytest.approx(recall_score(y, p))
    assert m["false_adult_rate"] == pytest.approx(1 - m["recall"])
    assert m["tp"] + m["fn"] + m["fp"] + m["tn"] == 300


def test_fbeta_zero_cases():
    assert fbeta(0.0, 1.0) == 0.0 and fbeta(1.0, 1.0) == pytest.approx(1.0)


def test_age_metrics_and_bands():
    true = np.array([5, 15, 20, 40])
    m = age_metrics(true, true + np.array([1, -2, 3, -4]))
    assert m["mae"] == pytest.approx(2.5) and m["rmse"] == pytest.approx(np.sqrt(7.5))
    assert (m["mae_0_12"], m["mae_13_17"], m["mae_18_21"], m["mae_22_mais"]) == (1, 2, 3, 4)


def test_head_metrics_keys_and_counts():
    ages = np.array([10, 12, 16, 20, 30, 40])
    scores = np.array([0.9, 0.8, 0.7, 0.3, 0.2, 0.1])
    m = head_metrics(ages, 18, scores, 0.5)
    assert (m["n_pos"], m["n_neg"]) == (3, 3)
    assert m["recall_op"] == 1.0 and m["precision_op"] == 1.0 and m["pr_auc"] == pytest.approx(1.0)
    neg = head_metrics(ages, 18, -ages.astype(float), -17.0)  # escore fora de [0,1]: sem métricas no 0,5
    assert np.isnan(neg["f2_05"])
