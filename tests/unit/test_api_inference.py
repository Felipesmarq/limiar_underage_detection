"""Spec 008: inferência, erros e contrato com um champion falso (CA1–CA3)."""

import uuid

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api_contract import assert_conforms, contract_routes
from limiar.api.app import ApiSettings, create_app
from limiar.api.champion import ChampionModel, StaticProvider

SHA = "a" * 64
DOWN_DB = "postgresql://x:y@127.0.0.1:1/nada"  # banco inacessível: /v1/health fica degraded


class FakePyfunc:
    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        out = {"predicted_age": 20 + 100 * X[:, 0]}
        for T in (12, 18):
            out[f"p_{T}"] = 1 / (1 + np.exp(-50 * X[:, 1] + (T - 15)))
        return pd.DataFrame(out)


def champion():
    meta = {"run_id": "r1", "backbone": "farl-vit-b16", "weights_sha256": SHA, "embedding_dim": 4,
            "heads": [{"threshold_age": 12, "operating_threshold": 0.3}, {"threshold_age": 18, "operating_threshold": 0.6}],
            "validation_metrics": {"mae": 4.5, "f2_at_recall_99": {"12": 0.9, "18": 0.8}}}
    return ChampionModel("limiar-multitask", "3", meta, FakePyfunc())


def unit(v):
    v = np.asarray(v, dtype=np.float64)
    return (v / np.linalg.norm(v)).tolist()


def req(emb=None, **kw):
    emb = emb if emb is not None else unit([0.1, 0.2, 0.3, 0.9])
    return {"backbone": "farl-vit-b16", "weights_sha256": SHA, "embedding_dim": len(emb), "embedding": emb, **kw}


@pytest.fixture()
def client():
    app = create_app(ApiSettings(database_url=DOWN_DB, refresh_s=3600), provider=StaticProvider(champion()))
    with TestClient(app) as c:
        yield c


@pytest.fixture()
def empty_client():
    app = create_app(ApiSettings(database_url=DOWN_DB, refresh_s=3600), provider=StaticProvider(None))
    with TestClient(app) as c:
        yield c


def test_routes_are_exactly_the_contract(client):
    app_routes = {(r.path, m) for r in client.app.routes if r.path.startswith("/v1") for m in r.methods}
    assert app_routes == contract_routes()


def test_health_and_model(client, empty_client):
    r = client.get("/v1/health")
    assert r.status_code == 200 and r.json() == {"status": "degraded", "db": "error", "model_loaded": True,
                                                 "model": champion().ref()}
    assert_conforms(r, "/v1/health", "get")
    r = client.get("/v1/model")
    assert r.status_code == 200 and r.json()["heads"][1] == {"threshold_age": 18, "operating_threshold": 0.6}
    assert_conforms(r, "/v1/model", "get")
    r = empty_client.get("/v1/health")
    assert r.json()["model_loaded"] is False and "model" not in r.json()
    assert_conforms(r, "/v1/health", "get")
    for path, method, body in (("/v1/model", "get", None), ("/v1/predict", "post", req()),
                               ("/v1/predict/batch", "post", {"items": [{**req(), "event_id": str(uuid.uuid4())}]})):
        r = empty_client.request(method, path, json=body)
        assert r.status_code == 503
        assert_conforms(r, path, method)


def test_predict_matches_model_and_float32_rule(client):
    body = req()
    r = client.post("/v1/predict", json=body)
    assert r.status_code == 200
    assert_conforms(r, "/v1/predict", "post")
    out = r.json()
    df = FakePyfunc().predict(np.asarray([body["embedding"]], dtype=np.float32))
    assert out["predicted_age"] == pytest.approx(df["predicted_age"][0], rel=1e-6)
    for h in out["heads"]:
        p = np.float32(df[f"p_{h['threshold_age']}"][0])
        assert h["probability"] == pytest.approx(float(p))
        assert h["is_minor"] == bool(p >= np.float32(h["operating_threshold"]))
    assert out["model"]["version"] == "3" and out["latency_ms"] >= 0


@pytest.mark.parametrize(
    "body,status",
    [
        (req(backbone="clip-vit-b16"), 409),
        (req(weights_sha256="b" * 64), 409),
        (req(emb=[0.5, 0.5, 0.5, 0.5, 0.0]), 422),  # embedding_dim do modelo é 4
        (req(embedding_dim=3), 422),  # embedding_dim ≠ len
        (req(emb=[1.0, 1.0, 0.0, 0.0]), 422),  # não normalizado
        ({**req(), "image_b64": "iVBOR"}, 422),  # additionalProperties: false
        ({**req(), "weights_sha256": "curto"}, 422),
    ],
)
def test_predict_errors_are_problem_json(client, body, status):
    r = client.post("/v1/predict", json=body)
    assert r.status_code == status, r.json()
    assert_conforms(r, "/v1/predict", "post")


def test_batch_order_and_invalid_items(client):
    ids = [str(uuid.uuid4()) for _ in range(4)]
    items = [{**req(emb=unit([0.1 * i, 0.5, 0.2, 0.4])), "event_id": e} for i, e in enumerate(ids, 1)]
    r = client.post("/v1/predict/batch", json={"items": items})
    assert r.status_code == 200 and [x["event_id"] for x in r.json()["results"]] == ids
    assert_conforms(r, "/v1/predict/batch", "post")
    single = client.post("/v1/predict", json={k: v for k, v in items[2].items() if k != "event_id"}).json()
    assert r.json()["results"][2]["predicted_age"] == pytest.approx(single["predicted_age"])

    bad = [dict(it) for it in items]
    bad[1]["embedding"] = [1.0, 1.0, 0.0, 0.0]
    bad[3] = {**bad[3], "extra": 1}
    r = client.post("/v1/predict/batch", json={"items": bad})
    assert r.status_code == 422
    assert_conforms(r, "/v1/predict/batch", "post")
    inv = r.json()["invalid_items"]
    assert [(x["index"], x["reason"]) for x in inv] == [(3, "schema")]  # schema primeiro (R4)
    bad[3] = items[3]
    r = client.post("/v1/predict/batch", json={"items": bad})
    assert [(x["index"], x["reason"], x["event_id"]) for x in r.json()["invalid_items"]] == [(1, "not_normalized", ids[1])]

    r = client.post("/v1/predict/batch", json={"items": [{**items[0], "backbone": "clip-vit-b16"}]})
    assert r.status_code == 409
    for body in ({"items": []}, {"items": items * 65}, {"itens": items}):
        r = client.post("/v1/predict/batch", json=body)
        assert r.status_code == 422
        assert_conforms(r, "/v1/predict/batch", "post")


def test_query_param_validation_is_problem_json(client):
    for path, params in (("/v1/predictions", {"limit": 0}), ("/v1/predictions", {"threshold_age": 14}),
                         ("/v1/predictions", {"device_id": "TOTEM"}), ("/v1/metrics/live", {"window_minutes": 5000})):
        r = client.get(path, params=params)
        assert r.status_code == 422
        assert_conforms(r, path, "get")


def test_api_fbeta_equals_evaluation_fbeta():
    from limiar.api.queries import fbeta as api_fbeta
    from limiar.evaluation.metrics import fbeta

    for p, r in ((0.5, 0.5), (0.9, 0.99), (0.0, 1.0), (1.0, 0.3)):
        assert api_fbeta(p, r) == fbeta(p, r)
