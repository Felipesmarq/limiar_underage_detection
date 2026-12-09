import numpy as np
from sklearn.linear_model import Ridge


def test_splits_folds_and_norm(data):
    utk = data.take(data.split != "external_test")
    frac = {s: np.mean(utk.split == s) for s in ("train", "val", "test", "stream")}
    assert abs(frac["train"] - 0.7) < 0.01 and all(abs(frac[s] - 0.1) < 0.01 for s in ("val", "test", "stream"))
    assert set(np.unique(data.fold[data.split == "train"])) == set(range(5))
    assert (data.fold[data.split != "train"] == -1).all()
    np.testing.assert_allclose(np.linalg.norm(data.X, axis=1), 1.0, atol=1e-5)


def test_age_is_recoverable(data):
    tr, te = data.subset("train"), data.subset("test")
    mae = np.abs(Ridge(alpha=1e-3).fit(tr.X, tr.age).predict(te.X) - te.age).mean()
    assert mae < 3


def test_external_set_has_subjects_and_more_minors(data):
    ext = data.subset("external_test")
    assert len(ext) == 1000 and (ext.subject_id != "").all()
    assert np.mean(ext.age < 18) > np.mean(data.subset("train").age < 18)
