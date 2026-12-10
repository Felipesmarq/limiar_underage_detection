import json

import pandas as pd
import pytest

from bootstrap_fixtures import FGNET_FILES, TEST_SOURCES, FakeDetector, make_fgnet_archive, make_utk_archive
from limiar.bootstrap.run import bootstrap, main
from limiar.bootstrap.sources import SourceError


@pytest.fixture()
def data_root(tmp_path):
    make_utk_archive(tmp_path / "raw", n=300)
    make_fgnet_archive(tmp_path / "raw")
    return tmp_path


def test_end_to_end_without_db(data_root):
    report = bootstrap(data_root, use_db=False, detector=FakeDetector(), sources=TEST_SOURCES)
    df = pd.read_csv(data_root / "processed" / "manifest.csv")
    assert len(df) == report["total"]
    assert report["descartes"]["utkface"] == {"nome_invalido": 3, "etnia_invalida": 1, "idade_fora_do_intervalo": 1}
    assert report["descartes"]["fgnet"] == {"nome_invalido": 1, "sem_rosto": 1}
    n_fg_ok = len(FGNET_FILES) - 2
    assert report["contagens"]["fgnet/external_test"] == n_fg_ok and report["fgnet_pessoas"] == 5
    assert sum(v for k, v in report["contagens"].items() if k.startswith("utkface/")) == 300
    assert all(f["sha256_observado"] and not f["verificado"] for f in report["fontes"])
    for p in df.file_path:  # todo caminho relativo aponta para uma imagem dentro do volume
        assert (data_root / p).is_file() and not p.startswith("/")
    assert df.loc[df.split != "train", "fold"].isna().all()
    assert json.loads((data_root / "processed" / "bootstrap_report.json").read_text())["total"] == len(df)


def test_rerun_is_idempotent(data_root):
    bootstrap(data_root, use_db=False, detector=FakeDetector(), sources=TEST_SOURCES)
    first = (data_root / "processed" / "manifest.csv").read_bytes()
    bootstrap(data_root, use_db=False, detector=FakeDetector(), sources=TEST_SOURCES)
    assert (data_root / "processed" / "manifest.csv").read_bytes() == first


def test_wrong_hash_fails_with_file_name(data_root):
    bad = {**TEST_SOURCES, "utkface": {**TEST_SOURCES["utkface"], "sha256": "0" * 64}}
    with pytest.raises(SourceError, match="UTKFace.tar.gz"):
        bootstrap(data_root, use_db=False, detector=FakeDetector(), sources=bad)


def test_cli_exit_code_when_source_missing(tmp_path, caplog):
    assert main(["--data-dir", str(tmp_path), "--no-db"]) == 2
    assert "UTKFace" in caplog.text


def test_manifest_is_world_readable(data_root):
    """O edge-sim (spec 005) lê o manifesto com outro usuário: o arquivo não pode nascer 0600."""
    import stat

    bootstrap(data_root, use_db=False, detector=FakeDetector(), sources=TEST_SOURCES)
    mode = (data_root / "processed" / "manifest.csv").stat().st_mode
    assert mode & stat.S_IROTH
