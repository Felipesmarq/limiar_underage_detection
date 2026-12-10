"""Spec 007, CA3 (promoção) e CA4 (etapas que pulam o que já existe) com MLflow em SQLite."""

import mlflow
import numpy as np
import pytest
import torch

from limiar.config import CONFIGS, EXPERIMENTS
from limiar.models.multitask import MultiAgeNet
from limiar.pipeline import train_steps
from limiar.pipeline.promote import promote
from limiar.serving.pyfunc import build_metadata, log_pyfunc

pytestmark = pytest.mark.slow
SHA_F, SHA_C = "f" * 64, "c" * 64


@pytest.fixture()
def tracking(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    yield
    mlflow.set_tracking_uri(None)


def fake_round(f2_values, config="F", with_model=True, max_epochs=None):
    """Imita o que experiments.run grava: run-pai (tags) e filhos com métricas e modelo."""
    cfg = CONFIGS[config]
    mlflow.set_experiment(cfg.experiment)
    sha = SHA_C if cfg.backbone == "clip-vit-b16" else SHA_F
    with mlflow.start_run(run_name=config):
        mlflow.set_tags({"protocolo": "A", "dados": "reais"})
        mlflow.log_params({"max_epochs": max_epochs or cfg.max_epochs})
        for i, v in enumerate(f2_values):
            with mlflow.start_run(run_name=f"{config}-s{42 + i}", nested=True):
                mlflow.log_params({"backbone_weights_sha256": sha})
                mlflow.log_metric("val.h18.f2_op", v)
                if with_model:
                    torch.manual_seed(i)
                    meta = build_metadata(cfg, 512, sha, {T: 0.5 for T in cfg.heads}, 4.0, {T: v for T in cfg.heads})
                    log_pyfunc(MultiAgeNet.from_config(cfg), meta, input_example=np.zeros((1, 512), np.float32))


def test_promotion_by_validation_only(tracking):
    fake_round([0.70, 0.80])
    d1 = promote("F", "lm-teste")
    assert d1.promoted and d1.version == "1" and "não havia champion" in d1.reason
    assert promote("F", "lm-teste").promoted is False  # mesmo candidato: nem versão nova nem troca
    fake_round([0.75])  # candidato pior: vira v2, mas o champion continua a v1
    d2 = promote("F", "lm-teste")
    assert not d2.promoted and d2.version == "1" and d2.candidate_value == pytest.approx(0.75)
    fake_round([0.90])  # candidato melhor: v3 vira champion
    d3 = promote("F", "lm-teste")
    assert d3.promoted and d3.version == "3" and d3.champion_value == pytest.approx(0.80)
    client = mlflow.MlflowClient()
    assert str(client.get_model_version_by_alias("lm-teste", "champion").version) == "3"
    assert "v3 0.9000" in client.get_model_version("lm-teste", "3").tags["promovido_por"]


def test_promotion_recovers_a_better_older_version(tracking):
    """O caso real v1 × v2: a v2 (pior na validação) virou champion só porque não havia nenhum."""
    from limiar.experiments.register import register

    fake_round([0.84])  # rodada 1
    assert register("F", name="lm-teste", dados="reais")[0] == "1"
    fake_round([0.73])  # rodada 2
    assert register("F", name="lm-teste", dados="reais")[0] == "2"
    client = mlflow.MlflowClient()
    client.set_registered_model_alias("lm-teste", "champion", "2")  # como a promoção antiga deixou
    d = promote("F", "lm-teste")
    assert d.promoted and d.version == "1" and d.champion_value == pytest.approx(0.73)
    assert str(client.get_model_version_by_alias("lm-teste", "champion").version) == "1"
    assert "antes: v2 0.7300" in client.get_model_version("lm-teste", "1").tags["promovido_por"]
    assert promote("F", "lm-teste").promoted is False  # estável: rodar de novo não troca


def test_train_steps_detect_done_work(tracking):
    shas = {"farl-vit-b16": SHA_F, "clip-vit-b16": SHA_C}
    assert not train_steps.paper_done(shas) and not train_steps.lopo_done(SHA_F) and not train_steps.classic_done(SHA_F)
    for exp in ("04-multitarefa", "05-cabecas-13-16", "06-backbone-clip"):
        for name in EXPERIMENTS[exp]:
            fake_round([0.5], config=name, with_model=False)
    assert train_steps.paper_done(shas)
    assert not train_steps.paper_done({**shas, "farl-vit-b16": "0" * 64})  # outros pesos: refaz
    fake_round([0.5], config="F", with_model=False, max_epochs=20)  # rodada antiga não conta como a atual
    assert train_steps.paper_done(shas)

    for name in ("m0", "F"):
        mlflow.set_experiment(CONFIGS[name].experiment)
        with mlflow.start_run(run_name=f"{name}-lopo"):
            mlflow.set_tags({"protocolo": "B", "dados": "reais"})
            mlflow.log_params({"backbone_weights_sha256": SHA_F, "max_epochs": CONFIGS[name].max_epochs})
    assert train_steps.lopo_done(SHA_F)

    mlflow.set_experiment("03-otimizacao-hiperparametros")
    for tarefa in ("idade", "menor18"):
        with mlflow.start_run(run_name=f"final-{tarefa}"):
            mlflow.set_tags({"tipo": "final", "dados": "reais", "tarefa": tarefa})
            mlflow.log_params({"backbone_weights_sha256": SHA_F})
    assert train_steps.classic_done(SHA_F) and not train_steps.classic_done("1" * 64)
