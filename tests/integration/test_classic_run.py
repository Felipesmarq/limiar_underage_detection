"""Spec 003, CA1: experimentos 01, 02 e 03 de ponta a ponta com dados sintéticos."""

import mlflow
import pytest

from limiar.classic.run import main

pytestmark = pytest.mark.slow


def test_all_experiments_and_report(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    report = tmp_path / "comparacao.md"
    main(["--experiment", "todos", "--synthetic", "--synthetic-n", "900", "--synthetic-subjects", "12",
          "--families", "linear,knn,arvore", "--n-trials", "2", "--tracking-uri", uri, "--report", str(report)])
    mlflow.set_tracking_uri(uri)
    try:
        runs = mlflow.search_runs(experiment_names=["01-baseline", "02-comparacao-modelos", "03-otimizacao-hiperparametros"])
        tipos = runs["tags.tipo"].value_counts().to_dict()
        assert tipos["final"] == 2 and tipos["selecao"] == 1 and tipos["busca"] == 6  # 2 optuna + 1 grid, por tarefa
        final = runs[runs["tags.tipo"] == "final"]
        for col in ("metrics.test.mae", "metrics.fgnet.mae", "metrics.lopo.mae", "metrics.lopo.f2_op", "metrics.test.f2_op"):
            assert final[col].notna().any(), col
        sel = runs[runs["tags.tipo"] == "selecao"].iloc[0]
        assert sel["params.selecao.idade"] == "knn,arvore" or sel["params.selecao.idade"] == "arvore,knn"
        text = report.read_text()
        assert "final (otimizado" in text and "baseline" in text and text.count("|") > 40
    finally:
        mlflow.set_tracking_uri(None)
