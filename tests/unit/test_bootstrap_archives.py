import io
import tarfile
import zipfile

import pytest

from limiar.bootstrap.archives import UnsafeArchiveError, extract


def _tar(path, names):
    with tarfile.open(path, "w:gz") as tf:
        for n in names:
            info = tarfile.TarInfo(n)
            info.size = 1
            tf.addfile(info, io.BytesIO(b"x"))


def test_extract_tar_and_zip_and_skip_when_marker_exists(tmp_path):
    _tar(tmp_path / "a.tar.gz", ["A/1.jpg", "A/2.jpg"])
    out = extract(tmp_path / "a.tar.gz", tmp_path / "out_a", "ab" * 32)
    assert sorted(p.name for p in (out / "A").iterdir()) == ["1.jpg", "2.jpg"]
    (out / "A" / "1.jpg").unlink()
    extract(tmp_path / "a.tar.gz", tmp_path / "out_a", "ab" * 32)  # marcador: não extrai de novo
    assert not (out / "A" / "1.jpg").exists()
    extract(tmp_path / "a.tar.gz", tmp_path / "out_a", "cd" * 32)  # outra versão: refaz
    assert (out / "A" / "1.jpg").exists()

    with zipfile.ZipFile(tmp_path / "b.zip", "w") as zf:
        zf.writestr("B/x.jpg", b"1")
    assert (extract(tmp_path / "b.zip", tmp_path / "out_b", "ef" * 32) / "B" / "x.jpg").exists()


@pytest.mark.parametrize("bad", ["../fora.jpg", "/etc/passwd", "A/../../fora.jpg"])
def test_traversal_rejected(tmp_path, bad):
    _tar(tmp_path / "t.tar.gz", [bad])
    with pytest.raises(UnsafeArchiveError):
        extract(tmp_path / "t.tar.gz", tmp_path / "o1", "00" * 32)
    with zipfile.ZipFile(tmp_path / "z.zip", "w") as zf:
        zf.writestr(bad, b"1")
    with pytest.raises(UnsafeArchiveError):
        extract(tmp_path / "z.zip", tmp_path / "o2", "11" * 32)
    assert not (tmp_path / "fora.jpg").exists()
