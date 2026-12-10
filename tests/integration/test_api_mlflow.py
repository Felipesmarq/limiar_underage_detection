"""Spec 008, CA2 e CA5 com MLflow real (SQLite) e o modelo pyfunc da spec 004."""

import mlflow
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from api_contract import assert_conforms
from limiar.api.app import ApiSettings, create_app
from limiar.api.champion import MlflowChampionProvider
from limiar.config import CONFIGS
from limiar.models.multitask import MultiAgeNet
from limiar.serving.pyfunc import build_metadata, log_pyfunc

pytestmark = pytest.mark.slow
NAME = "limiar-multitask-teste"


@pytest.fixture()
def registry(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    mlflow.set_experiment("api")
    versions = []
    for seed in (1, 2):
        torch.manual_seed(seed)
        net = MultiAgeNet.from_config(CONFIGS["F"])
        meta = build_metadata(CONFIGS["F"], 512, "a" * 64, {12: 0.4, 15: 0.5, 18: 0.6, 21: 0.7}, 4.0,
                              {12: 0.9, 15: 0.9, 18: 0.8, 21: 0.8})
        with mlflow.start_run() as run:
            meta["run_id"] = run.info.run_id
            log_pyfunc(net, meta, input_example=np.zeros((1, 512), np.float32))
        versions.append(mlflow.register_model(f"runs:/{run.info.run_id}/model", NAME).version)
    yield mlflow.MlflowClient(), versions
    mlflow.set_tracking_uri(None)


def emb(seed=0):
    v = np.random.default_rng(seed).normal(size=512)
    return (v / np.linalg.norm(v)).tolist()


def test_champion_alias_serving_and_switch(registry):
    client, (v1, v2) = registry
    provider = MlflowChampionProvider(NAME)
    assert provider.refresh() is False and provider.current is None  # sem alias: sem modelo

    client.set_registered_model_alias(NAME, "champion", v1)
    assert provider.refresh() is True and provider.current.version == str(v1)
    assert provider.refresh() is False  # mesma versão: não recarrega

    app = create_app(ApiSettings(database_url="postgresql://x:y@127.0.0.1:1/n", refresh_s=3600), provider=provider)
    body = {"backbone": "farl-vit-b16", "weights_sha256": "a" * 64, "embedding_dim": 512, "embedding": emb()}
    with TestClient(app) as c:
        r = c.post("/v1/predict", json=body)
        assert r.status_code == 200
        assert_conforms(r, "/v1/predict", "post")
        direct = mlflow.pyfunc.load_model(f"models:/{NAME}/{v1}").predict(np.asarray([body["embedding"]], np.float32))
        assert r.json()["predicted_age"] == pytest.approx(float(direct["predicted_age"][0]), rel=1e-5)  # CA2
        assert [h["threshold_age"] for h in r.json()["heads"]] == [12, 15, 18, 21]
        assert_conforms(c.get("/v1/model"), "/v1/model", "get")

        client.set_registered_model_alias(NAME, "champion", v2)  # CA5: troca sem reiniciar
        provider.refresh()
        r2 = c.post("/v1/predict", json=body)
        assert r2.json()["model"]["version"] == str(v2) and r2.json()["predicted_age"] != r.json()["predicted_age"]

        client.delete_registered_model_alias(NAME, "champion")
        provider.refresh()
        assert c.post("/v1/predict", json=body).status_code == 503
