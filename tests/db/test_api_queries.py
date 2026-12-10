"""Spec 008, CA4: /v1/predictions, /v1/metrics/live e /v1/devices com linhas semeadas."""

import uuid
from datetime import datetime, timedelta, timezone

import numpy as np
import psycopg
import pytest
from fastapi.testclient import TestClient

from api_contract import assert_conforms
from limiar.api.app import ApiSettings, create_app
from limiar.api.champion import ChampionModel, StaticProvider

pytestmark = pytest.mark.db
NOW = datetime.now(timezone.utc)
EMB = (np.ones(4) / 2).tolist()


def seed(url):
    """5 eventos; predições do champion (v1) e uma de outro modelo (v2), que fica fora da qualidade."""
    ev = {}
    with psycopg.connect(url, autocommit=True) as c:
        c.execute("INSERT INTO raw.device (device_id, site_label, last_status, last_status_at) "
                  "VALUES ('totem-01', 'Totem simulado 01', 'online', %s), ('totem-02', NULL, NULL, NULL)", (NOW,))
        rows = [  # nome, device, minutos atrás, label, idade predita, (minor12, minor18), latência
            ("e1", "totem-01", 5, 10, 12.0, (True, True), 100.0),
            ("e2", "totem-01", 10, 15, 20.0, (False, False), 200.0),
            ("e3", "totem-02", 15, 30, 25.0, (False, True), 300.0),
            ("e4", "totem-02", 20, None, 40.0, (False, False), 400.0),
            ("e5", "totem-01", 120, 5, 6.0, (True, True), 50.0),  # fora da janela de 60 min
        ]
        for name, dev, mins, label, age, minors, lat in rows:
            eid = str(uuid.uuid4())
            ev[name] = eid
            t = NOW - timedelta(minutes=mins)
            c.execute(
                "INSERT INTO raw.embedding_event (event_id, device_id, schema_version, captured_at, published_at,"
                " received_at, backbone, backbone_weights_sha256, embedding_dim, embedding, face_detector, face_score,"
                " face_bbox_norm, label_age, label_source, label_sample_id) VALUES (%s,%s,'1.0',%s,%s,%s,"
                " 'farl-vit-b16',%s,4,%s,'precropped',1,'{0,0,1,1}',%s,%s,%s)",
                (eid, dev, t, t, t, "a" * 64, EMB, label, "utkface" if label else None, f"s:{name}" if label else None),
            )
            for version, mins_after, heads in (("1", 1, minors), *((("2", 2, (False, False)),) if name == "e1" else ())):
                pid = c.execute(
                    "INSERT INTO ml.prediction (event_id, model_name, model_version, model_run_id, predicted_age,"
                    " predicted_at, latency_ms) VALUES (%s,'limiar-multitask',%s,'r',%s,%s,%s) RETURNING prediction_id",
                    (eid, version, age, t + timedelta(minutes=mins_after), lat),
                ).fetchone()[0]
                for T, minor in zip((12, 18), heads):
                    c.execute("INSERT INTO ml.prediction_head VALUES (%s,%s,%s,%s,%s)",
                              (pid, T, 0.9 if minor else 0.1, 0.5, minor))
    return ev


@pytest.fixture()
def client(clean_db):
    meta = {"run_id": "r", "backbone": "farl-vit-b16", "weights_sha256": "a" * 64, "embedding_dim": 4,
            "heads": [{"threshold_age": 12, "operating_threshold": 0.5}, {"threshold_age": 18, "operating_threshold": 0.5}],
            "validation_metrics": {"mae": 4.0}}
    app = create_app(ApiSettings(database_url=clean_db, refresh_s=3600),
                     provider=StaticProvider(ChampionModel("limiar-multitask", "1", meta, None)))
    with TestClient(app) as c:
        c.ev = seed(clean_db)
        yield c


def test_live_metrics_hand_computed(client):
    r = client.get("/v1/metrics/live", params={"window_minutes": 60})
    assert r.status_code == 200
    assert_conforms(r, "/v1/metrics/live", "get")
    m = r.json()
    # Janela de 60 min: e1–e4 (4 eventos, 3 rotulados) e 5 predições (e1 v1 e v2, e2, e3, e4).
    assert (m["n_events"], m["n_labeled"], m["n_rejected"], m["n_predicted"]) == (4, 3, 0, 5)
    assert m["events_per_minute"] == pytest.approx(4 / 60)
    # Latências na janela: 100 (e1 v1), 100 (e1 v2), 200, 300, 400 → p50 = 200; p95 = 300 + 0,8·100 = 380.
    assert m["latency_ms_p50"] == pytest.approx(200) and m["latency_ms_p95"] == pytest.approx(380)
    assert m["mae"] == pytest.approx((2 + 5 + 5) / 3)  # só o champion v1 e só eventos rotulados
    h = {x["threshold_age"]: x for x in m["heads"]}
    # Cabeça 18: e1 TP, e2 FN (falso adulto), e3 FP → recall 0,5, precisão 0,5, F2 0,5.
    assert (h[18]["n_minor_true"], h[18]["n_adult_true"]) == (2, 1)
    assert h[18]["recall"] == pytest.approx(0.5) and h[18]["false_adult_rate"] == pytest.approx(0.5)
    assert h[18]["precision"] == pytest.approx(0.5) and h[18]["f2"] == pytest.approx(0.5)
    # Cabeça 12: e1 TP, e2 e e3 TN → recall 1, precisão 1.
    assert (h[12]["recall"], h[12]["precision"], h[12]["f2"], h[12]["n_adult_true"]) == (1.0, 1.0, pytest.approx(1.0), 2)
    devs = {d["device_id"]: d for d in m["devices"]}
    assert devs["totem-02"]["status"] == "unknown" and devs["totem-01"]["events_in_window"] == 2


def test_predictions_filters(client):
    ev = client.ev
    r = client.get("/v1/predictions")
    assert r.status_code == 200
    assert_conforms(r, "/v1/predictions", "get")
    items = r.json()["items"]
    assert len(items) == 6 and items[0]["predicted_at"] >= items[-1]["predicted_at"]
    r = client.get("/v1/predictions", params={"only_minor": True, "threshold_age": 18})
    assert {(x["event_id"], x["model"]["version"]) for x in r.json()["items"]} == {
        (ev["e1"], "1"), (ev["e3"], "1"), (ev["e5"], "1")}
    r = client.get("/v1/predictions", params={"only_minor": True, "threshold_age": 12})
    assert {x["event_id"] for x in r.json()["items"]} == {ev["e1"], ev["e5"]}
    r = client.get("/v1/predictions", params={"device_id": "totem-02"})
    assert {x["event_id"] for x in r.json()["items"]} == {ev["e3"], ev["e4"]}
    since = (NOW - timedelta(minutes=60)).isoformat()
    r = client.get("/v1/predictions", params={"since": since, "limit": 2})
    assert len(r.json()["items"]) == 2
    e4 = next(x for x in client.get("/v1/predictions").json()["items"] if x["event_id"] == ev["e4"])
    assert e4.get("label_age") is None  # nulo sai omitido (exclude_none); o contrato aceita os dois


def test_devices(client):
    r = client.get("/v1/devices")
    assert r.status_code == 200
    assert_conforms(r, "/v1/devices", "get")
    items = {d["device_id"]: d for d in r.json()["items"]}
    assert items["totem-01"]["status"] == "online" and items["totem-01"]["site_label"] == "Totem simulado 01"
    assert items["totem-02"]["status"] == "unknown" and "last_status_at" not in items["totem-02"]
    h = client.get("/v1/health").json()
    assert h["db"] == "ok" and h["status"] == "ok"
