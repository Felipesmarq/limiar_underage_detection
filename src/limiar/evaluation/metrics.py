"""Métricas fixadas no Art. 4 da constituição (spec 004, R11)."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score

from limiar.evaluation.operating_point import decide

AGE_BANDS = {"0_12": (0, 13), "13_17": (13, 18), "18_21": (18, 22), "22_mais": (22, 1000)}


def _div(a: float, b: float) -> float:
    return float(a / b) if b else float("nan")


def fbeta(precision: float, recall: float, beta: float = 2.0) -> float:
    if not (precision > 0 and recall > 0):
        return 0.0
    b2 = beta * beta
    return (1 + b2) * precision * recall / (b2 * precision + recall)


def age_metrics(true_age: np.ndarray, predicted_age: np.ndarray) -> dict[str, float]:
    err = np.asarray(predicted_age, dtype=np.float64) - np.asarray(true_age, dtype=np.float64)
    out = {
        "mae": float(np.abs(err).mean()),
        "rmse": float(np.sqrt((err**2).mean())),
    }
    for name, (lo, hi) in AGE_BANDS.items():
        m = (true_age >= lo) & (true_age < hi)
        out[f"mae_{name}"] = float(np.abs(err[m]).mean()) if m.any() else float("nan")
        out[f"n_{name}"] = int(m.sum())
    return out


def confusion(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, int]:
    y_true, y_pred = np.asarray(y_true, bool), np.asarray(y_pred, bool)
    return {
        "tp": int((y_true & y_pred).sum()),
        "fn": int((y_true & ~y_pred).sum()),  # falso adulto
        "fp": int((~y_true & y_pred).sum()),
        "tn": int((~y_true & ~y_pred).sum()),
    }


def decision_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    c = confusion(y_true, y_pred)
    recall = _div(c["tp"], c["tp"] + c["fn"])
    precision = _div(c["tp"], c["tp"] + c["fp"])
    return {
        **{k: float(v) for k, v in c.items()},
        "recall": recall,
        "precision": precision,
        "specificity": _div(c["tn"], c["tn"] + c["fp"]),
        "false_adult_rate": _div(c["fn"], c["tp"] + c["fn"]),
        "f2": fbeta(0.0 if np.isnan(precision) else precision, 0.0 if np.isnan(recall) else recall),
    }


def head_metrics(
    true_age: np.ndarray, threshold_age: int, scores: np.ndarray, operating_threshold: float
) -> dict[str, float]:
    """Métricas de uma cabeça: no ponto de operação (sufixo _op), no limiar 0,5 (_05) e PR-AUC.

    O limiar 0,5 só faz sentido para probabilidades; para outros escores sai NaN.
    """
    y = np.asarray(true_age) < threshold_age
    out: dict[str, float] = {"n_pos": float(y.sum()), "n_neg": float((~y).sum())}
    out["operating_threshold"] = float(operating_threshold)
    out.update({f"{k}_op": v for k, v in decision_metrics(y, decide(scores, operating_threshold)).items()})
    is_prob = bool(np.all((scores >= 0) & (scores <= 1)))
    if is_prob:
        d05 = decision_metrics(y, decide(scores, 0.5))
        out.update({f"{k}_05": d05[k] for k in ("recall", "precision", "f2")})
    else:
        out.update({f"{k}_05": float("nan") for k in ("recall", "precision", "f2")})
    out["pr_auc"] = float(average_precision_score(y, scores)) if 0 < y.sum() < len(y) else float("nan")
    return out
