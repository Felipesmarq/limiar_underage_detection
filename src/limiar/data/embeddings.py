"""Embeddings reais do banco para `EmbeddingSet` (spec 003, R1; spec 004, T11).

Lê `ml.bootstrap_embedding` + `ml.bootstrap_sample` de um backbone (sem o split `stream`,
que é só da demonstração ao vivo), confere a consistência e guarda um cache `.npz` em
`data/processed/cache/`. A chave do cache inclui o hash dos pesos, o número de linhas e
a última alteração, então qualquer mudança no banco invalida o cache.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import psycopg

from limiar.data.dataset import EmbeddingSet
from limiar.settings import data_dir, database_url

log = logging.getLogger(__name__)

_STATS_SQL = """
SELECT count(*), array_agg(DISTINCT e.weights_sha256), max(e.extracted_at), max(s.created_at)
FROM ml.bootstrap_embedding e JOIN ml.bootstrap_sample s USING (sample_id)
WHERE e.backbone = %(backbone)s AND s.split <> 'stream'
"""

_LOAD_SQL = """
SELECT s.sample_id, s.age, s.split, s.fold, s.subject_id, e.embedding
FROM ml.bootstrap_embedding e JOIN ml.bootstrap_sample s USING (sample_id)
WHERE e.backbone = %(backbone)s AND s.split <> 'stream'
ORDER BY s.sample_id
"""


class EmbeddingLoadError(RuntimeError):
    pass


@dataclass(frozen=True)
class LoadResult:
    data: EmbeddingSet
    from_cache: bool
    cache_file: Path


def _cache_key(backbone: str, n: int, sha: str, extracted_at, created_at) -> str:
    raw = f"{backbone}|{sha}|{n}|{extracted_at}|{created_at}".encode()
    return hashlib.sha256(raw).hexdigest()[:16]


def _validate(data: EmbeddingSet) -> None:
    train = data.split == "train"
    if data.fold is None or (data.fold[train] < 0).any() or (data.fold[train] > 4).any():
        raise EmbeddingLoadError("amostra de treino sem fold 0–4: rode o bootstrap (spec 001) de novo")
    norms = np.linalg.norm(data.X, axis=1)
    if np.abs(norms - 1).max() > 1e-3:
        raise EmbeddingLoadError("embedding não normalizado no banco")


def load_embeddings(
    backbone: str = "farl-vit-b16",
    url: str | None = None,
    cache_dir: Path | None = None,
    use_cache: bool = True,
) -> LoadResult:
    cache_dir = cache_dir or data_dir() / "processed" / "cache"
    with psycopg.connect(url or database_url()) as conn:
        n, hashes, extracted_at, created_at = conn.execute(_STATS_SQL, {"backbone": backbone}).fetchone()
        if not n:
            raise EmbeddingLoadError(
                f"nenhum embedding de {backbone} no banco: rode python -m limiar.embeddings.extract --backbone {backbone}"
            )
        hashes = [h for h in (hashes or []) if h]
        if len(hashes) != 1:
            raise EmbeddingLoadError(
                f"{backbone} tem embeddings de {len(hashes)} versões de pesos ({', '.join(h[:12] for h in hashes)}); "
                "refaça a extração para que todos usem os mesmos pesos (Art. 7.3)"
            )
        sha = hashes[0].strip()
        cache_file = cache_dir / f"{backbone}-{sha[:12]}-{_cache_key(backbone, n, sha, extracted_at, created_at)}.npz"
        if use_cache and cache_file.is_file():
            z = np.load(cache_file, allow_pickle=False)
            data = EmbeddingSet(
                X=z["X"], age=z["age"], split=z["split"], sample_id=z["sample_id"], fold=z["fold"],
                subject_id=z["subject_id"], backbone=backbone, weights_sha256=sha,
            )
            _validate(data)
            return LoadResult(data, True, cache_file)

        rows = conn.execute(_LOAD_SQL, {"backbone": backbone}).fetchall()

    data = EmbeddingSet(
        X=np.asarray([r[5] for r in rows], dtype=np.float32),
        age=np.asarray([r[1] for r in rows], dtype=np.int16),
        split=np.asarray([r[2] for r in rows]),
        sample_id=np.asarray([r[0] for r in rows]),
        fold=np.asarray([-1 if r[3] is None else r[3] for r in rows], dtype=np.int16),
        subject_id=np.asarray(["" if r[4] is None else r[4] for r in rows]),
        backbone=backbone,
        weights_sha256=sha,
    )
    _validate(data)
    if use_cache:
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = cache_file.with_suffix(".tmp.npz")
        np.savez(tmp, X=data.X, age=data.age, split=data.split, sample_id=data.sample_id,
                 fold=data.fold, subject_id=data.subject_id)
        tmp.replace(cache_file)
    log.info("%d embeddings de %s carregados do banco (pesos %s…)", len(data), backbone, sha[:12])
    return LoadResult(data, False, cache_file)
