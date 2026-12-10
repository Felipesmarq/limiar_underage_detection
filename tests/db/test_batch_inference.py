"""Spec 007, CA2: batch_inference com a API de verdade (champion falso) e Postgres descartável."""

import uuid
from datetime import datetime, timedelta, timezone

import numpy as np
import psycopg
import pytest
from fastapi.testclient import TestClient

from limiar.api.app import ApiSettings, create_app
from limiar.api.champion import ChampionModel, StaticProvider
from limiar.pipeline.batch_inference import run
from api_fakes import FakePyfunc

pytestmark = pytest.mark.db
SHA = "a" * 64


class TestClientApi:
    def __init__(self, client):
        self.c = client

    def get_model(self):
        r = self.c.get("/v1/model")
        return r.status_code, r.json()

    def predict_batch(self, items):
        r = self.c.post("/v1/predict/batch", json={"items": items})
        return r.status_code, r.json()


def champion():
    meta = {"run_id": "r1", "backbone": "farl-vit-b16", "weights_sha256": SHA, "embedding_dim": 4,
            "heads": [{"threshold_age": 12, "operating_threshold": 0.3}, {"threshold_age": 18, "operating_threshold": 0.6}],
            "validation_metrics": {"mae": 4.5}}
    return ChampionModel("limiar-multitask", "7", meta, FakePyfunc())


def seed(url):
    rng = np.random.default_rng(0)
    ids = {}
    now = datetime.now(timezone.utc)
    with psycopg.connect(url, autocommit=True) as c:
        c.execute("INSERT INTO raw.device (device_id) VALUES ('totem-01')")
        specs = [("ok1", "farl-vit-b16", True), ("ok2", "farl-vit-b16", True), ("ruim", "farl-vit-b16", False),
                 ("ok3", "farl-vit-b16", True), ("clip", "clip-vit-b16", True)]
        for i, (name, bb, norm) in enumerate(specs):
            v = rng.normal(size=4)
            v = (v / np.linalg.norm(v)) if norm else v * 3
            eid = str(uuid.uuid4())
            ids[name] = eid
            t = now - timedelta(seconds=30 - i)
            c.execute(
                "INSERT INTO raw.embedding_event (event_id, device_id, schema_version, captured_at, published_at,"
                " received_at, backbone, backbone_weights_sha256, embedding_dim, embedding, face_detector, face_score,"
                " face_bbox_norm) VALUES (%s,'totem-01','1.0',%s,%s,%s,%s,%s,4,%s,'precropped',1,'{0,0,1,1}')",
                (eid, t, t, t, bb, SHA, v.astype(np.float32).tolist()),
            )
    return ids


def q(url, sql):
    with psycopg.connect(url) as c:
        return c.execute(sql).fetchall()


def test_batch_inference_end_to_end(clean_db):
    ids = seed(clean_db)
    app = create_app(ApiSettings(database_url=clean_db, refresh_s=3600), provider=StaticProvider(champion()))
    with TestClient(app) as tc:
        api = TestClientApi(tc)
        s = run(api, clean_db, "teste-1", batch_size=2)
        # Lote 1 (ok1, ok2) ok; lote 2 (ruim, ok3) 422 → só "ruim" vira falha; lote 3 (ok3) ok.
        assert (s.predicted, s.failed_events, s.batches) == (3, 1, 3)
        preds = q(clean_db, "SELECT event_id::text, model_version, latency_ms FROM ml.prediction")
        assert {p[0] for p in preds} == {ids["ok1"], ids["ok2"], ids["ok3"]}
        assert all(p[1] == "7" and p[2] > 0 for p in preds)
        assert q(clean_db, "SELECT count(*) FROM ml.prediction_head") == [(6,)]  # 2 cabeças × 3
        assert q(clean_db, "SELECT event_id::text, reason FROM ml.prediction_failure") == [(ids["ruim"], "not_normalized")]
        statuses = sorted(r[0] for r in q(clean_db, "SELECT status FROM ml.inference_batch"))
        assert statuses == ["failed", "success", "success"]
        pending = q(clean_db, "SELECT event_id::text FROM ml.v_pending_event")
        assert pending == [(ids["clip"],)]  # outro backbone fica pendente (ADR 0009)

        s2 = run(api, clean_db, "teste-2", batch_size=2)  # reexecução: nada novo
        assert (s2.predicted, s2.batches) == (0, 0)
        assert q(clean_db, "SELECT count(*) FROM ml.prediction") == [(3,)]
        # A restrição do banco (is_minor em float32) foi respeitada em todas as cabeças.
        assert q(clean_db, "SELECT bool_and(is_minor = (probability >= operating_threshold)) FROM ml.prediction_head") == [(True,)]


def test_no_champion_is_a_noop(clean_db):
    seed(clean_db)
    app = create_app(ApiSettings(database_url=clean_db, refresh_s=3600), provider=StaticProvider(None))
    with TestClient(app) as tc:
        s = run(TestClientApi(tc), clean_db, "teste")
    assert s.stopped == "sem champion" and q(clean_db, "SELECT count(*) FROM ml.inference_batch") == [(0,)]
