import numpy as np
import pandas as pd

from limiar.bootstrap.samples import Sample
from limiar.bootstrap.splits import assign_splits
from limiar.bootstrap.store import write_manifest
from limiar.data.synthetic import FGNET_LIKE_BANDS, sample_ages
from limiar.eda.figures import generate_all, positives_table


def _manifest(path):
    rng = np.random.default_rng(0)
    ages = sample_ages(3000, rng)
    ids = [f"utkface:{i}" for i in range(len(ages))]
    split, fold = assign_splits(ids, ages)
    s = [
        Sample(i, "utkface", None, int(a), int(rng.integers(0, 2)), int(rng.integers(0, 5)), f"x/{i}.jpg",
               "precropped", None, sp, int(f) if f >= 0 else None)
        for i, a, sp, f in zip(ids, ages, split, fold)
    ]
    fg_ages = sample_ages(400, rng, FGNET_LIKE_BANDS)
    s += [
        Sample(f"fgnet:{i}", "fgnet", f"{i % 82:03d}", int(a), None, None, f"y/{i}.jpg", "yunet",
               float(rng.uniform(0.5, 1)), "external_test")
        for i, a in enumerate(fg_ages)
    ]
    return write_manifest(s, path)


def test_generates_six_figures_and_two_tables(tmp_path):
    paths = generate_all(_manifest(tmp_path / "manifest.csv"), tmp_path / "eda")
    pngs = [p for p in paths if p.suffix == ".png"]
    assert len(pngs) == 6 and all(p.stat().st_size > 5000 for p in pngs)
    t = pd.read_csv(tmp_path / "eda" / "positivos_por_limiar.csv")
    assert set(t.limiar) == {12, 13, 15, 16, 18, 21}
    assert (pd.read_csv(tmp_path / "eda" / "contagens_por_split.csv").n > 0).all()


def test_positives_table_counts():
    df = pd.DataFrame({"dataset": ["utkface"] * 4, "split": ["val"] * 4, "age": [5, 14, 17, 30]})
    t = positives_table(df).set_index("limiar")
    assert t.loc[12, "n_pos"] == 1 and t.loc[18, "n_pos"] == 3 and t.loc[18, "prevalencia"] == 0.75
