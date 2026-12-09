"""Critérios CA2 e CA6 da spec 004 e a CLI de ponta a ponta, com dados sintéticos."""

import json
import subprocess
import sys

import mlflow
import numpy as np
import pytest

from limiar.config import CONFIGS
from limiar.evaluation.metrics import age_metrics, head_metrics
from limiar.evaluation.operating_point import threshold_for_recall
from limiar.experiments.run import main as run_main
from limiar.models.multitask import predict
from limiar.serving.pyfunc import build_metadata, log_pyfunc
from limiar.training.trainer import train

pytestmark = pytest.mark.slow


@pytest.fixture()
def tracking(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # artefatos do backend sqlite caem em ./mlruns do tmp
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment("testes")  # não herdar o experimento ativo de outro teste (outro banco)
    yield uri
    mlflow.set_tracking_uri(None)


@pytest.fixture(scope="module")
def trained_f(data):
    tr, va = data.subset("train"), data.subset("val")
    return train(CONFIGS["F"], tr, va)


def test_ca2_model_f_learns_synthetic(data, trained_f):
    va, te = data.subset("val"), data.subset("test")
    pv, pt = predict(trained_f.model, va.X), predict(trained_f.model, te.X)
    t18 = threshold_for_recall(pv.minor_prob[18], va.age < 18)
    assert age_metrics(te.age, pt.predicted_age)["mae"] < 3
    assert head_metrics(te.age, 18, pt.minor_prob[18], t18)["f2_op"] > 0.8


def test_ca6_pyfunc_reloaded_in_new_process_matches(data, trained_f, tracking, tmp_path):
    va = data.subset("val")
    pv = predict(trained_f.model, va.X)
    thresholds = {T: threshold_for_recall(pv.minor_prob[T], va.age < T) for T in CONFIGS["F"].heads}
    meta = build_metadata(CONFIGS["F"], 512, "a" * 64, thresholds, 1.0, {T: 0.9 for T in thresholds})
    with mlflow.start_run() as run:
        log_pyfunc(trained_f.model, meta, input_example=va.X[:2])

    X = va.X[:100]
    np.save(tmp_path / "X.npy", X)
    script = (
        "import mlflow, numpy as np, sys; mlflow.set_tracking_uri(sys.argv[1]);"
        "m = mlflow.pyfunc.load_model(f'runs:/{sys.argv[2]}/model');"
        "m.predict(np.load(sys.argv[3])).to_csv(sys.argv[4], index=False)"
    )
    subprocess.run(
        [sys.executable, "-c", script, tracking, run.info.run_id, str(tmp_path / "X.npy"), str(tmp_path / "out.csv")],
        check=True, cwd=tmp_path,
    )
    import pandas as pd

    out = pd.read_csv(tmp_path / "out.csv")
    expected = predict(trained_f.model, X)
    np.testing.assert_allclose(out["predicted_age"], expected.predicted_age, rtol=1e-5, atol=1e-4)
    for T in CONFIGS["F"].heads:
        np.testing.assert_allclose(out[f"p_{T}"], expected.minor_prob[T], rtol=1e-5, atol=1e-6)

    meta_back = json.loads(mlflow.artifacts.load_text(f"runs:/{run.info.run_id}/model/artifacts/limiar_model.json"))
    assert set(meta_back) >= {"backbone", "weights_sha256", "embedding_dim", "heads", "validation_metrics"}


def test_cli_logs_parent_and_children(tracking):
    run_main([
        "--experiment", "04-multitarefa", "--runs", "m0,F", "--seeds", "42,43",
        "--synthetic", "--synthetic-n", "1500", "--tracking-uri", tracking,
    ])
    runs = mlflow.search_runs(experiment_names=["04-multitarefa"])
    parents = runs[runs["tags.mlflow.parentRunId"].isna()]
    assert sorted(parents["tags.mlflow.runName"]) == ["F", "m0"]
    assert len(runs) == 6
    f_parent = parents[parents["tags.mlflow.runName"] == "F"].iloc[0]
    assert not np.isnan(f_parent["metrics.test.h18.f2_op.mean"])
    m0_parent = parents[parents["tags.mlflow.runName"] == "m0"].iloc[0]
    assert "metrics.test.h13_regra_idade.f2_op.mean" in runs.columns  # baseline avaliado nas 6 cabeças
    assert not np.isnan(m0_parent["metrics.fgnet.age.mae.mean"])
    child = runs[runs["tags.mlflow.runName"] == "F-s42"].iloc[0]
    files = {a.path for a in mlflow.MlflowClient().list_artifacts(child["run_id"], "graficos/test")}
    assert {"graficos/test/curvas_pr.png", "graficos/test/residuos_idade.png", "graficos/test/confusao_h18.png"} <= files
