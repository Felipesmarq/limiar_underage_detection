"""Extração segura e idempotente dos compactados para data/interim/ (spec 001, R3)."""

from __future__ import annotations

import shutil
import tarfile
import zipfile
from pathlib import Path, PurePosixPath


class UnsafeArchiveError(RuntimeError):
    pass


def _check_member(name: str) -> None:
    p = PurePosixPath(name.replace("\\", "/"))
    if p.is_absolute() or ".." in p.parts or (p.parts and p.parts[0].endswith(":")):
        raise UnsafeArchiveError(f"entrada insegura no compactado: {name!r}")


def extract(archive: Path, dest: Path, sha256: str) -> Path:
    """Extrai `archive` em `dest`. Pula se o marcador da mesma versão (hash) existir."""
    marker = dest / f".extraido-{sha256[:16]}"
    if marker.exists():
        return dest
    if dest.exists():
        shutil.rmtree(dest)
    tmp = dest.with_name(dest.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)

    name = archive.name.lower()
    if name.endswith((".tar.gz", ".tgz", ".tar")):
        with tarfile.open(archive) as tf:
            for m in tf.getmembers():
                _check_member(m.name)
                if m.issym() or m.islnk():
                    raise UnsafeArchiveError(f"link no compactado: {m.name!r}")
            tf.extractall(tmp, filter="data")
    elif name.endswith(".zip"):
        with zipfile.ZipFile(archive) as zf:
            for n in zf.namelist():
                _check_member(n)
            zf.extractall(tmp)
    else:
        raise ValueError(f"formato não suportado: {archive.name}")

    tmp.rename(dest)
    marker.touch()
    return dest
