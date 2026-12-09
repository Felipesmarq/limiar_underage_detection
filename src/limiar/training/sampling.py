"""Amostragem balanceada por idade (Eq. 7 do paper; spec 004, R7)."""

from __future__ import annotations

import numpy as np

# Fronteiras das 12 faixas: [0,4), [4,8), ..., [36,42), [42,50), [50, inf).
AGE_BIN_EDGES = (4, 8, 12, 16, 20, 24, 28, 32, 36, 42, 50)
N_AGE_BINS = len(AGE_BIN_EDGES) + 1


def age_bins(ages: np.ndarray) -> np.ndarray:
    return np.digitize(np.asarray(ages), AGE_BIN_EDGES)


def balanced_weights(ages: np.ndarray) -> np.ndarray:
    """P(i) proporcional a 1 / (tamanho da faixa de i). Todas as faixas presentes pesam igual."""
    bins = age_bins(ages)
    counts = np.bincount(bins, minlength=N_AGE_BINS)
    w = 1.0 / counts[bins]
    return w / w.sum()


def epoch_indices(
    n: int, rng: np.random.Generator, weights: np.ndarray | None = None
) -> np.ndarray:
    """Índices de uma época: N sorteios com reposição pelos pesos, ou uma permutação."""
    if weights is None:
        return rng.permutation(n)
    return rng.choice(n, size=n, replace=True, p=weights)
