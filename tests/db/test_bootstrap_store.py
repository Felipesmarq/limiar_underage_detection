import psycopg
import pytest

from bootstrap_fixtures import TEST_SOURCES, FakeDetector, make_fgnet_archive, make_utk_archive
from limiar.bootstrap.run import bootstrap

pytestmark = pytest.mark.db


def _rows(url):
    with psycopg.connect(url) as conn:
        return conn.execute(
            "SELECT sample_id, dataset, subject_id, age, gender, race, split, fold, file_path,"
            " face_detector, face_score, created_at FROM ml.bootstrap_sample ORDER BY sample_id"
        ).fetchall()


def test_bootstrap_writes_db_and_is_idempotent(tmp_path, clean_db):
    make_utk_archive(tmp_path / "raw", n=120)
    make_fgnet_archive(tmp_path / "raw")
    report = bootstrap(tmp_path, clean_db, use_db=True, detector=FakeDetector(), sources=TEST_SOURCES)
    first = _rows(clean_db)
    assert len(first) == report["total"]
    assert {r[1] for r in first} == {"utkface", "fgnet"}
    assert all(r[2] for r in first if r[1] == "fgnet")  # subject_id obrigatório no FG-NET
    bootstrap(tmp_path, clean_db, use_db=True, detector=FakeDetector(), sources=TEST_SOURCES)
    assert _rows(clean_db) == first  # CA7, inclusive created_at
