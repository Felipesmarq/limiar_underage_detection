"""Conjunto de embeddings com rótulos, comum aos dados sintéticos e reais."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SPLITS = ("train", "val", "test", "stream", "external_test")


@dataclass(frozen=True)
class EmbeddingSet:
    """Embeddings L2-normalizados e metadados de cada amostra.

    Espelha `ml.bootstrap_embedding` + `ml.bootstrap_sample` (contracts/db/01_schema.sql).
    """

    X: np.ndarray  # float32, (n, d)
    age: np.ndarray  # int, (n,)
    split: np.ndarray  # str, (n,)
    sample_id: np.ndarray  # str, (n,)
    fold: np.ndarray | None = None  # int, -1 fora do treino
    subject_id: np.ndarray | None = None  # str, obrigatório no FG-NET
    backbone: str = "farl-vit-b16"
    weights_sha256: str = "0" * 64

    def __post_init__(self) -> None:
        n = len(self.X)
        if self.X.ndim != 2:
            raise ValueError("X deve ser 2-D")
        for name in ("age", "split", "sample_id", "fold", "subject_id"):
            arr = getattr(self, name)
            if arr is not None and len(arr) != n:
                raise ValueError(f"{name} tem {len(arr)} itens, X tem {n}")
        if len(np.unique(self.sample_id)) != n:
            raise ValueError("sample_id repetido: possível vazamento entre splits")
        bad = set(np.unique(self.split)) - set(SPLITS)
        if bad:
            raise ValueError(f"splits desconhecidos: {sorted(bad)}")

    def __len__(self) -> int:
        return len(self.X)

    @property
    def dim(self) -> int:
        return self.X.shape[1]

    def take(self, mask: np.ndarray) -> EmbeddingSet:
        def pick(a):
            return None if a is None else a[mask]

        return EmbeddingSet(
            X=self.X[mask],
            age=self.age[mask],
            split=self.split[mask],
            sample_id=self.sample_id[mask],
            fold=pick(self.fold),
            subject_id=pick(self.subject_id),
            backbone=self.backbone,
            weights_sha256=self.weights_sha256,
        )

    def subset(self, split: str) -> EmbeddingSet:
        return self.take(self.split == split)
