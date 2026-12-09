"""Embeddings sintéticos para testar o pipeline sem os datasets (spec 004, R19).

A idade é codificada de forma suave e não linear no vetor (bases radiais projetadas
num espaço de 512 dimensões), mais ruído isotrópico, e o vetor é L2-normalizado
como o embedding do FaRL. Os números obtidos aqui não têm valor científico.
"""

from __future__ import annotations

import numpy as np

from limiar.config import EMBEDDING_DIM
from limiar.data.dataset import EmbeddingSet

# Distribuição de idades parecida com a do UTKFace: muitos bebês, poucos adolescentes,
# massa entre 20 e 40 anos e cauda longa. (início, fim exclusivo, peso)
UTK_LIKE_BANDS = [
    (0, 5, 0.12),
    (5, 13, 0.07),
    (13, 18, 0.05),
    (18, 22, 0.06),
    (22, 41, 0.45),
    (41, 61, 0.17),
    (61, 91, 0.08),
]
# "FG-NET sintético": maioria de menores, como o FG-NET real.
FGNET_LIKE_BANDS = [
    (0, 13, 0.45),
    (13, 18, 0.20),
    (18, 30, 0.25),
    (30, 70, 0.10),
]

_STRATA_EDGES = (13, 18, 22)  # faixas do Art. 4: 0–12, 13–17, 18–21, 22+
_N_CENTERS = 24
_WIDTH = 5.0


def sample_ages(n: int, rng: np.random.Generator, bands=UTK_LIKE_BANDS) -> np.ndarray:
    weights = np.array([w for _, _, w in bands])
    which = rng.choice(len(bands), size=n, p=weights / weights.sum())
    lo = np.array([b[0] for b in bands])[which]
    hi = np.array([b[1] for b in bands])[which]
    return rng.integers(lo, hi).astype(np.int16)


def make_projection(rng: np.random.Generator, dim: int = EMBEDDING_DIM) -> np.ndarray:
    return rng.normal(size=(_N_CENTERS, dim)) / np.sqrt(_N_CENTERS)


def encode_ages(
    ages: np.ndarray, projection: np.ndarray, rng: np.random.Generator, noise: float
) -> np.ndarray:
    """`noise` é a razão entre o desvio do ruído e o do sinal, por coordenada."""
    centers = np.linspace(0, 90, _N_CENTERS)
    phi = np.exp(-0.5 * ((ages[:, None] - centers[None, :]) / _WIDTH) ** 2)
    signal = phi @ projection
    X = signal + noise * signal.std() * rng.normal(size=signal.shape)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    return X.astype(np.float32)


def make_synthetic(
    n: int = 6000,
    seed: int = 0,
    dim: int = EMBEDDING_DIM,
    noise: float = 0.6,
    n_folds: int = 5,
    n_external: int = 0,
    n_subjects: int = 82,
    backbone: str = "farl-vit-b16",
) -> EmbeddingSet:
    """Gera um conjunto com splits 70/10/10/10 (train/val/test/stream) estratificados
    pelas faixas etárias do Art. 4, e folds 0..n_folds-1 no treino.

    Com `n_external > 0`, acrescenta um "FG-NET sintético" (split `external_test`):
    `n_subjects` pessoas, maioria de menores e 30% mais ruído (mudança de domínio).
    """
    rng = np.random.default_rng(seed)
    projection = make_projection(rng, dim)

    ages = sample_ages(n, rng)
    X = encode_ages(ages, projection, rng, noise)
    split = np.empty(n, dtype=object)
    fold = np.full(n, -1, dtype=np.int16)
    strata = np.digitize(ages, _STRATA_EDGES)
    for s in np.unique(strata):
        idx = rng.permutation(np.flatnonzero(strata == s))
        cut = np.round(np.cumsum([0.7, 0.1, 0.1]) * len(idx)).astype(int)
        for name, part in zip(("train", "val", "test", "stream"), np.split(idx, cut)):
            split[part] = name
        train_idx = idx[: cut[0]]
        fold[train_idx] = np.arange(len(train_idx)) % n_folds
    sample_id = np.array([f"synthetic-utk:{i}" for i in range(n)])
    subject = np.full(n, "", dtype=object)

    if n_external:
        ext_ages = sample_ages(n_external, rng, FGNET_LIKE_BANDS)
        X = np.vstack([X, encode_ages(ext_ages, projection, rng, noise * 1.3)])
        ages = np.concatenate([ages, ext_ages])
        split = np.concatenate([split, np.full(n_external, "external_test", dtype=object)])
        fold = np.concatenate([fold, np.full(n_external, -1, dtype=np.int16)])
        sample_id = np.concatenate(
            [sample_id, np.array([f"synthetic-fgnet:{i}" for i in range(n_external)])]
        )
        people = rng.integers(0, n_subjects, size=n_external)
        subject = np.concatenate([subject, np.array([f"p{p:03d}" for p in people], dtype=object)])

    return EmbeddingSet(
        X=X,
        age=ages,
        split=split.astype(str),
        sample_id=sample_id,
        fold=fold,
        subject_id=subject.astype(str),
        backbone=backbone,
        weights_sha256="0" * 64,
    )
