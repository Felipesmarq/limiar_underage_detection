"""Spec 002: CA5–CA8 (extração com banco), com Postgres descartável e encoder falso."""

import hashlib

import numpy as np
import psycopg
import pytest
from PIL import Image

import limiar.embeddings.encoder as encoder_mod
from limiar.embeddings.extract import main, run_extraction

pytestmark = pytest.mark.db

# (sample_id, dataset, subject_id, age, split, fold, file_path)
SAMPLES = [
    ("utkface:25_0_0_a", "utkface", None, 25, "train", 0, "raw/utkface/25_0_0_a.jpg"),
    ("utkface:16_1_0_b", "utkface", None, 16, "val", None, "raw/utkface/16_1_0_b.jpg"),
    ("utkface:40_0_1_c", "utkface", None, 40, "test", None, "raw/utkface/40_0_1_c.jpg"),
    ("utkface:30_1_2_d", "utkface", None, 30, "stream", None, "raw/utkface/30_1_2_d.jpg"),
    ("fgnet:001A05", "fgnet", "001", 5, "external_test", None, "processed/fgnet/001A05.jpg"),
]


class FakeEncoder:
    """Vetor determinístico derivado dos pixels; conta as imagens codificadas."""

    embedding_dim = 512

    def __init__(self, sha="a" * 64, name="farl-vit-b16"):
        self.name, self.weights_sha256, self.calls = name, sha, 0

    def encode(self, images):
        self.calls += len(images)
        out = []
        for im in images:
            seed = int(hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()[:8], 16)
            v = np.random.default_rng(seed).normal(size=512)
            out.append(v / np.linalg.norm(v))
        return np.array(out, dtype=np.float32)


@pytest.fixture()
def bootstrap(clean_db, tmp_path, monkeypatch):
    monkeypatch.setenv("LIMIAR_DATA_DIR", str(tmp_path))
    rng = np.random.default_rng(0)
    with psycopg.connect(clean_db) as conn:
        for sid, ds, subj, age, split, fold, fp in SAMPLES:
            p = tmp_path / fp
            p.parent.mkdir(parents=True, exist_ok=True)
            mode_gray = ds == "fgnet"
            arr = rng.integers(0, 255, (200, 200) if mode_gray else (200, 200, 3), dtype=np.uint8)
            Image.fromarray(arr).save(p, "JPEG")
            conn.execute(
                "INSERT INTO ml.bootstrap_sample (sample_id, dataset, subject_id, age, split, fold, file_path, face_detector)"
                " VALUES (%s,%s,%s,%s,%s,%s,%s,%s)",
                (sid, ds, subj, age, split, fold, fp, "yunet" if ds == "fgnet" else "precropped"),
            )
    return clean_db


def rows(url):
    with psycopg.connect(url) as conn:
        return conn.execute(
            "SELECT sample_id, backbone, weights_sha256, embedding_dim, embedding FROM ml.bootstrap_embedding ORDER BY sample_id"
        ).fetchall()


def test_ca5_extracts_eligible_skips_stream_and_cached(bootstrap):
    enc = FakeEncoder()
    s = run_extraction(enc, bootstrap, batch_size=2)
    assert (s.pending, s.extracted, s.failed) == (4, 4, [])
    got = rows(bootstrap)
    assert [r[0] for r in got] == sorted(x[0] for x in SAMPLES if x[4] != "stream")
    for sid, backbone, sha, dim, emb in got:
        assert (backbone, sha, dim, len(emb)) == ("farl-vit-b16", "a" * 64, 512, 512)
        assert abs(np.linalg.norm(emb) - 1) < 1e-3

    again = run_extraction(enc, bootstrap)
    assert (again.pending, again.extracted) == (0, 0) and enc.calls == 4

    with_stream = run_extraction(enc, bootstrap, include_stream=True)
    assert with_stream.extracted == 1 and len(rows(bootstrap)) == 5


def test_ca6_new_weights_hash_replaces_rows(bootstrap):
    run_extraction(FakeEncoder(sha="a" * 64), bootstrap)
    s = run_extraction(FakeEncoder(sha="b" * 64), bootstrap)
    got = rows(bootstrap)
    assert s.extracted == 4 and len(got) == 4 and {r[2] for r in got} == {"b" * 64}


def test_other_backbone_is_independent(bootstrap):
    run_extraction(FakeEncoder(), bootstrap)
    s = run_extraction(FakeEncoder(name="clip-vit-b16", sha="c" * 64), bootstrap)
    assert s.extracted == 4 and len(rows(bootstrap)) == 8


def test_ca7_missing_or_escaping_file_is_reported(bootstrap, tmp_path):
    (tmp_path / "raw/utkface/16_1_0_b.jpg").unlink()
    with psycopg.connect(bootstrap) as conn:
        conn.execute("UPDATE ml.bootstrap_sample SET file_path='../fora.jpg' WHERE sample_id='utkface:40_0_1_c'")
    s = run_extraction(FakeEncoder(), bootstrap)
    assert s.extracted == 2 and sorted(f[0] for f in s.failed) == ["utkface:16_1_0_b", "utkface:40_0_1_c"]
    assert len(rows(bootstrap)) == 2


def test_ca7_cli_exit_code_and_ca8_benchmark_writes_nothing(bootstrap, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(encoder_mod, "load_encoder", lambda backbone, threads=4: FakeEncoder())
    assert main(["--backbone", "farl-vit-b16", "--database-url", bootstrap, "--benchmark", "3"]) == 0
    out = capsys.readouterr().out
    assert "imagens/s" in out and "4 pendentes" in out
    assert rows(bootstrap) == []

    (tmp_path / "raw/utkface/25_0_0_a.jpg").unlink()
    assert main(["--backbone", "farl-vit-b16", "--database-url", bootstrap]) == 1
    assert "1 falhas" in capsys.readouterr().out and len(rows(bootstrap)) == 3
