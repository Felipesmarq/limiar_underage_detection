"""Spec 003, CA7 (e spec 004, T11): carregamento dos embeddings reais do banco."""

import numpy as np
import psycopg
import pytest

from limiar.data.embeddings import EmbeddingLoadError, load_embeddings

pytestmark = pytest.mark.db


def _seed(url, n=40, shas=("a" * 64,)):
    rng = np.random.default_rng(0)
    with psycopg.connect(url) as conn, conn.cursor() as cur:
        for i in range(n):
            split = ["train", "train", "train", "val", "test", "stream"][i % 6]
            fold = (i % 5) if split == "train" else None
            cur.execute(
                "INSERT INTO ml.bootstrap_sample (sample_id, dataset, age, split, fold, file_path, face_detector)"
                " VALUES (%s, 'utkface', %s, %s, %s, %s, 'precropped')",
                (f"utkface:{i:03d}", int(rng.integers(1, 80)), split, fold, f"x/{i}.jpg"),
            )
            v = rng.normal(size=8)
            v = (v / np.linalg.norm(v)).astype(np.float32).tolist()
            cur.execute(
                "INSERT INTO ml.bootstrap_embedding (sample_id, backbone, weights_sha256, embedding_dim, embedding)"
                " VALUES (%s, 'farl-vit-b16', %s, 8, %s)",
                (f"utkface:{i:03d}", shas[i % len(shas)], v),
            )


def test_loads_without_stream_and_uses_cache(clean_db, tmp_path):
    _seed(clean_db)
    first = load_embeddings("farl-vit-b16", clean_db, cache_dir=tmp_path)
    assert not first.from_cache and first.cache_file.is_file()
    d = first.data
    assert "stream" not in set(d.split) and len(d) == 34  # 6 das 40 são stream (i % 6 == 5)
    assert d.weights_sha256 == "a" * 64 and d.dim == 8
    assert (d.fold[d.split != "train"] == -1).all()
    second = load_embeddings("farl-vit-b16", clean_db, cache_dir=tmp_path)
    assert second.from_cache
    np.testing.assert_array_equal(second.data.X, d.X)
    assert list(second.data.sample_id) == list(d.sample_id)


def test_cache_invalidated_when_db_changes(clean_db, tmp_path):
    _seed(clean_db)
    load_embeddings("farl-vit-b16", clean_db, cache_dir=tmp_path)
    with psycopg.connect(clean_db) as conn:
        conn.execute("DELETE FROM ml.bootstrap_sample WHERE sample_id = 'utkface:000'")
    assert not load_embeddings("farl-vit-b16", clean_db, cache_dir=tmp_path).from_cache


def test_two_weight_versions_rejected(clean_db, tmp_path):
    _seed(clean_db, shas=("a" * 64, "b" * 64))
    with pytest.raises(EmbeddingLoadError, match="2 versões"):
        load_embeddings("farl-vit-b16", clean_db, cache_dir=tmp_path)


def test_empty_backbone_rejected(clean_db, tmp_path):
    with pytest.raises(EmbeddingLoadError, match="extract"):
        load_embeddings("clip-vit-b16", clean_db, cache_dir=tmp_path)
