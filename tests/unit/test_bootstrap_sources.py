import hashlib
import logging

import pytest

from limiar.bootstrap.sources import SourceError, locate_dataset, load_sources, verify


def test_versioned_sources_have_required_fields():
    s = load_sources()
    assert set(s) == {"utkface", "fgnet", "yunet"}
    assert s["yunet"]["url"].startswith("https://")
    for spec in s.values():
        assert spec["sha256"] is None or len(spec["sha256"]) == 64


def test_verify_ok_wrong_and_unconfirmed(tmp_path, caplog):
    f = tmp_path / "a.bin"
    f.write_bytes(b"limiar")
    good = hashlib.sha256(b"limiar").hexdigest()
    assert verify(f, good, "x").verificado
    with pytest.raises(SourceError, match="a.bin"):
        verify(f, "0" * 64, "x")
    with caplog.at_level(logging.WARNING):
        c = verify(f, None, "x")
    assert not c.verificado and c.sha256_observado == good and "não confirmado" in caplog.text


def test_locate_prefers_archive_then_folder_then_fails(tmp_path):
    spec = {"arquivo": "D.zip", "pasta": "D", "sha256": None, "origem": "site X"}
    with pytest.raises(SourceError, match="site X"):
        locate_dataset(tmp_path, "d", spec)
    (tmp_path / "D").mkdir()
    assert locate_dataset(tmp_path, "d", spec)[0] == tmp_path / "D"
    (tmp_path / "D.zip").write_bytes(b"z")
    assert locate_dataset(tmp_path, "d", spec)[0] == tmp_path / "D.zip"
