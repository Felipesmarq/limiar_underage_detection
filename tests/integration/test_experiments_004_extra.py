"""Spec 004: protocolo B (T14), registro (T15) e tabela de hipóteses (T16) com dados sintéticos."""

import mlflow
import numpy as np
import pytest

from limiar.config import CONFIGS
from limiar.data.synthetic import make_synthetic
from limiar.experiments import hypotheses, lopo, register
from limiar.experiments.run import main as run_main

pytestmark = pytest.mark.slow


@pytest.fixture()
def tracking(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    mlflow.set_tracking_uri(uri)
    yield uri
    mlflow.set_tracking_uri(None)


def test_lopo_protocol_b_never_leaks():
    data = make_synthetic(n=600, seed=2, n_external=150, n_subjects=10)
    for name in ("m0", "F"):
        out = lopo.run_lopo(CONFIGS[name].with_seed(42), data)
        assert out.n_people == 10
        # O teste é de vazamento, não de qualidade: com ~100 amostras por rodada, as 20 épocas
        # do ADR 0012 dão poucos passos e o modelo fica subtreinado (risco registrado no ADR).
        assert np.isfinite(out.metrics["lopo.age.mae"]) and out.metrics["lopo.age.mae"] >= 0
        key = "lopo.h18_regra_idade.f2_op" if name == "m0" else "lopo.h18.f2_op"
        assert not np.isnan(out.metrics[key])


def test_register_and_hypotheses(tracking, tmp_path):
    common = ["--seeds", "42,43", "--synthetic", "--synthetic-n", "1500", "--tracking-uri", tracking]
    run_main(["--experiment", "04-multitarefa", "--runs", "m0,F", *common])
    run_main(["--experiment", "05-cabecas-13-16", *common])
    run_main(["--experiment", "06-backbone-clip", "--runs", "F-clip", *common])

    version, run_id, value = register.register("F", name="limiar-teste", dados="sinteticos")
    assert version == "1" and 0 <= value <= 1
    children = mlflow.search_runs(experiment_names=["04-multitarefa"], filter_string="tags.mlflow.runName LIKE 'F-s%'")
    assert value == pytest.approx(children["metrics.val.h18.f2_op"].max())

    path = hypotheses.write(tmp_path / "hipoteses.md", dados="sinteticos")
    text = path.read_text()
    for h in ("H1", "H2", "H3", "H4", "H5"):
        assert f"## {h}" in text
    assert "incompleta" not in text  # todas as comparações tiveram dados
    assert text.count("`") >= 20  # run_ids citados
