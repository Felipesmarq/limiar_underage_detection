"""Interface entre as specs 001 e 002: o bootstrap grava amostras que a extração consegue ler."""

import numpy as np
import psycopg
import pytest
import torch
from open_clip.model import CLIPVisionCfg

from bootstrap_fixtures import TEST_SOURCES, FakeDetector, make_fgnet_archive, make_utk_archive
from limiar.bootstrap.run import bootstrap
from limiar.embeddings.encoder import ImageEncoder, build_vision_tower
from limiar.embeddings.extract import run_extraction

pytestmark = pytest.mark.db


def test_bootstrap_then_extract(tmp_path, clean_db, monkeypatch):
    monkeypatch.setenv("LIMIAR_DATA_DIR", str(tmp_path))
    make_utk_archive(tmp_path / "raw", n=60)
    make_fgnet_archive(tmp_path / "raw")
    report = bootstrap(tmp_path, clean_db, use_db=True, detector=FakeDetector(), sources=TEST_SOURCES)

    torch.manual_seed(0)
    tower = build_vision_tower(CLIPVisionCfg(layers=1, width=64, patch_size=16, image_size=224))
    enc = ImageEncoder(name="farl-vit-b16", weights_sha256="f" * 64, model=tower)
    summary = run_extraction(enc, clean_db, batch_size=16)

    n_stream = report["contagens"].get("utkface/stream", 0)
    assert not summary.failed
    assert summary.extracted == report["total"] - n_stream  # stream fica fora por padrão
    with psycopg.connect(clean_db) as conn:
        rows = conn.execute(
            "SELECT s.dataset, e.embedding FROM ml.bootstrap_embedding e"
            " JOIN ml.bootstrap_sample s USING (sample_id) WHERE e.backbone = 'farl-vit-b16'"
        ).fetchall()
    assert {r[0] for r in rows} == {"utkface", "fgnet"}  # recortes do FG-NET e UTKFace legíveis
    norms = np.linalg.norm(np.array([r[1] for r in rows], dtype=np.float32), axis=1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-3)
    assert run_extraction(enc, clean_db).extracted == 0  # cache por hash
