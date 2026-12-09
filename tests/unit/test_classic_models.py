import numpy as np
import optuna
import pytest

from limiar.classic.models import (
    DEFAULTS, FAMILIES, KNN_GRID, TASKS, ClampedPCA, build_pipeline, default_trial_params, suggest,
)


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("family", FAMILIES)
def test_every_family_fits_both_tasks(task, family, small_data):
    tr = small_data.subset("train")
    y = tr.age.astype(float) if task == "idade" else (tr.age < 18).astype(int)
    pipe = build_pipeline(task, family, {"n_estimators": 20} if family in ("floresta", "adaboost") else None)
    pipe.fit(tr.X[:300], y[:300])
    assert pipe.steps[0][0] == "scaler" and pipe.steps[-1][0] == "model"
    if task == "menor18":
        assert pipe.predict_proba(tr.X[:5]).shape == (5, 2)


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("family", FAMILIES)
def test_defaults_lie_inside_the_search_space(task, family):
    """Os padrões (plan §2) são uma tentativa válida do espaço do Optuna (plan §3)."""
    params = suggest(optuna.trial.FixedTrial(default_trial_params(task, family)), task, family)
    for k, v in params.items():
        assert v == DEFAULTS[family][k] or (family == "linear" and task == "idade" and k == "C")


def test_knn_grid_matches_plan():
    assert len(KNN_GRID) == 16
    assert {g["n_neighbors"] for g in KNN_GRID} == {5, 15, 30, 60} and {g["pca"] for g in KNN_GRID} == {64, 128}


def test_clamped_pca():
    X = np.random.default_rng(0).normal(size=(40, 512))
    p = ClampedPCA(n_components=128, random_state=0).fit(X)
    assert p.n_components_ == 40 and p.transform(X).shape == (40, 40)


def test_unknown_names_rejected():
    with pytest.raises(ValueError):
        build_pipeline("idade", "svm")
    with pytest.raises(ValueError):
        build_pipeline("altura", "linear")


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("family", FAMILIES)
def test_every_family_can_be_saved_by_mlflow(task, family, small_data, tmp_path):
    """O modelo final pode ser qualquer família: todas precisam passar pelo skops do MLflow."""
    import mlflow.sklearn

    from limiar.classic.run import trusted_types

    tr = small_data.subset("train")
    y = tr.age.astype(float) if task == "idade" else (tr.age < 18).astype(int)
    small = {"n_estimators": 5} if family in ("floresta", "adaboost") else {}
    if family == "mlp":
        small = {"layers": "128"}
    pipe = build_pipeline(task, family, {**small, "pca": 32}).fit(tr.X[:200], y[:200])
    mlflow.sklearn.save_model(pipe, str(tmp_path / "m"), skops_trusted_types=trusted_types(pipe))
    loaded = mlflow.sklearn.load_model(str(tmp_path / "m"))
    np.testing.assert_allclose(loaded.predict(tr.X[:5]), pipe.predict(tr.X[:5]))
