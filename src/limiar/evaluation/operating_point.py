"""Ponto de operação com recall alvo, escolhido na validação (Art. 4; ADR 0006; spec 004, R10)."""

from __future__ import annotations

import math

import numpy as np

from limiar.config import TARGET_RECALL


def threshold_for_recall(
    scores: np.ndarray, is_positive: np.ndarray, recall: float = TARGET_RECALL
) -> float:
    """Maior limiar t (em float32) com recall >= `recall` na regra `score >= t`.

    É o ceil(recall * n_pos)-ésimo maior escore entre os positivos. Arredondar para
    float32 antes de comparar mantém a regra igual à do banco (ck_is_minor_consistent).
    """
    s = np.asarray(scores, dtype=np.float32)
    pos = np.sort(s[np.asarray(is_positive, dtype=bool)])[::-1]
    if len(pos) == 0:
        raise ValueError("sem positivos: não há como escolher o limiar")
    k = math.ceil(recall * len(pos) - 1e-9)
    return float(np.float32(pos[k - 1]))


def decide(scores: np.ndarray, threshold: float) -> np.ndarray:
    return np.asarray(scores, dtype=np.float32) >= np.float32(threshold)


def age_rule_score(predicted_age: np.ndarray) -> np.ndarray:
    """Escore do baseline do paper ("idade predita < τ"): quanto mais novo, maior.
    Com t escolhido sobre -idade, a regra vira idade <= -t."""
    return -np.asarray(predicted_age, dtype=np.float32)
