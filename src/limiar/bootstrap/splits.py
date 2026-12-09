"""Splits 70/10/10/10 e folds estratificados por faixa de idade (spec 001, R6, R7; Art. 5)."""

from __future__ import annotations

import numpy as np

from limiar import SEED
from limiar.training.sampling import age_bins

SPLITS = ("train", "val", "test", "stream")
CUTS = (0.7, 0.8, 0.9)
N_FOLDS = 5


def assign_splits(
    sample_ids: list[str] | np.ndarray, ages: np.ndarray, seed: int = SEED, n_folds: int = N_FOLDS
) -> tuple[np.ndarray, np.ndarray]:
    """Devolve (split, fold) por amostra; fold = -1 fora do treino.

    Determinístico e independente da ordem de entrada: as amostras são ordenadas por
    `sample_id` antes dos sorteios, e as faixas são percorridas em ordem crescente.
    """
    ids = np.asarray(sample_ids)
    if len(np.unique(ids)) != len(ids):
        raise ValueError("sample_id repetido")
    ages = np.asarray(ages)
    order = np.argsort(ids, kind="stable")
    bins = age_bins(ages)
    rng = np.random.default_rng(seed)

    split = np.empty(len(ids), dtype=object)
    fold = np.full(len(ids), -1, dtype=np.int16)
    for b in np.unique(bins):
        members = order[bins[order] == b]  # ordem canônica dentro da faixa
        perm = rng.permutation(members)
        cuts = np.round(np.array(CUTS) * len(perm)).astype(int)
        for name, part in zip(SPLITS, np.split(perm, cuts)):
            split[part] = name
        train = perm[: cuts[0]]
        # k-fold estratificado: dentro de cada faixa, rodízio sobre uma permutação.
        fold[rng.permutation(train)] = np.arange(len(train)) % n_folds
    return split.astype(str), fold
