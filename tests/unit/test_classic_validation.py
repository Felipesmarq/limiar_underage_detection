import numpy as np
import pytest

import limiar.classic.validation as V
from limiar.data.synthetic import make_synthetic


@pytest.fixture(scope="module")
def ds():
    return make_synthetic(n=900, seed=3, n_external=240, n_subjects=12)


def test_kfold_fits_preprocessing_inside_each_fold(ds):
    """CA2: o scaler de cada fold aprendeu a média só dos 4 folds de treino."""
    cv = V.kfold("idade", "linear", None, ds, keep_models=True)
    train = ds.subset("train")
    assert len(cv.models) == 5 and len({id(m) for m in cv.models}) == 5
    for k, pipe in enumerate(cv.models):
        np.testing.assert_allclose(pipe["scaler"].mean_, train.X[train.fold != k].mean(axis=0), rtol=1e-5, atol=1e-7)
        assert not np.allclose(pipe["scaler"].mean_, train.X.mean(axis=0))
    s = cv.summary()
    assert {"cv.mae.mean", "cv.mae.std", "fold0.mae", "cv.fit_seconds.mean"} <= set(s)


def test_kfold_calibrates_on_val_only(ds, monkeypatch):
    """CA3: o limiar da menor18 vem do `val`, disjunto de todo fold avaliado."""
    seen = []
    real = V.calibrate
    monkeypatch.setattr(V, "calibrate", lambda task, pipe, calib: seen.append(set(calib.sample_id)) or real(task, pipe, calib))
    V.kfold("menor18", "linear", None, ds)
    val_ids = set(ds.subset("val").sample_id)
    train_ids = set(ds.subset("train").sample_id)
    assert len(seen) == 5 and all(s == val_ids for s in seen) and not (val_ids & train_ids)


def test_assert_disjoint():
    V.assert_disjoint(np.array(["a"]), np.array(["b"]), "x")
    with pytest.raises(V.LeakageError):
        V.assert_disjoint(np.array(["a", "b"]), np.array(["b"]), "x")


def test_holdout_threshold_from_val_and_metrics(ds):
    ho = V.holdout("menor18", "linear", None, ds, ("test", "external_test"))
    assert set(ho.metrics) == {"test", "external_test"} and 0 <= ho.threshold <= 1
    assert ho.metrics["test"]["n_pos"] > 0 and "f2_op" in ho.metrics["test"]


@pytest.mark.parametrize("task", ["idade", "menor18"])
def test_lopo_never_mixes_people(ds, monkeypatch, task):
    """CA4: em cada rodada, a pessoa de teste não está no treino; cada pessoa é avaliada uma vez."""
    trained_on = []
    real_fit = V.fit
    monkeypatch.setattr(V, "fit", lambda t, f, p, d: trained_on.append(set(d.subject_id)) or real_fit(t, f, p, d))
    r = V.lopo(task, "linear", None, ds)
    people = sorted(set(ds.subset("external_test").subject_id))
    assert r.n_people == len(people) == len(trained_on)
    for person, train_people in zip(people, trained_on):
        assert person not in train_people
        assert len(train_people) <= len(people) - 1 - V.LOPO_CALIBRATION_PEOPLE + 1
    assert ("mae" if task == "idade" else "f2_op") in r.metrics


def test_lopo_requires_fgnet_with_subjects(ds):
    with pytest.raises(ValueError, match="external_test"):
        V.lopo("idade", "linear", None, ds.take(ds.split != "external_test"))
    from dataclasses import replace

    blank = replace(ds, subject_id=np.where(ds.split == "external_test", "", ds.subject_id))
    with pytest.raises(ValueError, match="subject_id"):
        V.lopo("idade", "linear", None, blank)
