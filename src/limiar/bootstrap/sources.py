"""Fontes do bootstrap: localização em data/raw/, SHA-256 e download do YuNet (spec 001, R1, R2, R10)."""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

SOURCES_FILE = Path(__file__).with_name("sources.json")


class SourceError(RuntimeError):
    """Fonte ausente ou com hash divergente. A mensagem diz o que fazer."""


@dataclass(frozen=True)
class SourceCheck:
    nome: str
    caminho: str
    sha256_esperado: str | None
    sha256_observado: str | None  # None para pastas (sem hash)
    verificado: bool


def load_sources(path: Path = SOURCES_FILE) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {k: v for k, v in data.items() if not k.startswith("_")}


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def verify(path: Path, expected: str | None, nome: str, display_name: str | None = None) -> SourceCheck:
    observed = sha256_file(path)
    if expected is None:
        log.warning(
            "%s: SHA-256 ainda não confirmado em sources.json. Observado: %s. "
            "Confira a origem e registre o hash em sources.json e data/README.md.",
            display_name or path.name, observed,
        )
        return SourceCheck(nome, str(path), None, observed, verificado=False)
    if observed != expected.lower():
        raise SourceError(
            f"{path}: SHA-256 {observed} difere do esperado {expected} em sources.json. "
            "O arquivo pode estar corrompido ou ser outra versão do dataset."
        )
    return SourceCheck(nome, str(path), expected, observed, verificado=True)


def locate_dataset(raw_dir: Path, nome: str, spec: dict) -> tuple[Path, SourceCheck]:
    """Devolve o compactado (com hash conferido) ou a pasta já extraída."""
    archive = raw_dir / spec["arquivo"]
    folder = raw_dir / spec["pasta"]
    if archive.is_file():
        return archive, verify(archive, spec.get("sha256"), nome)
    if folder.is_dir():
        log.warning("%s: usando a pasta %s sem conferência de hash (só compactados têm hash).", nome, folder)
        return folder, SourceCheck(nome, str(folder), spec.get("sha256"), None, verificado=False)
    raise SourceError(
        f"{nome}: não encontrei {archive} nem {folder}. Coloque o arquivo original em {raw_dir}/ "
        f"antes de subir o pipeline (ADR 0007). Origem: {spec.get('origem', 'ver data/README.md')}"
    )


def ensure_model(models_dir: Path, nome: str, spec: dict) -> tuple[Path, SourceCheck]:
    """Garante o arquivo de pesos em data/models/, baixando se faltar, e confere o hash."""
    target = models_dir / spec["arquivo"]
    if not target.is_file():
        models_dir.mkdir(parents=True, exist_ok=True)
        log.info("baixando %s de %s", spec["arquivo"], spec["url"])
        with tempfile.NamedTemporaryFile(dir=models_dir, delete=False) as tmp:
            with urllib.request.urlopen(spec["url"], timeout=60) as resp:  # noqa: S310 (URL versionada)
                shutil.copyfileobj(resp, tmp)
        tmp_path = Path(tmp.name)
        try:
            check = verify(tmp_path, spec.get("sha256"), nome, display_name=spec["arquivo"])
        except SourceError:
            tmp_path.unlink(missing_ok=True)
            raise
        tmp_path.chmod(0o644)  # o NamedTemporaryFile nasce 0600; containers com outro UID precisam ler
        tmp_path.replace(target)
        return target, SourceCheck(nome, str(target), check.sha256_esperado, check.sha256_observado, check.verificado)
    return target, verify(target, spec.get("sha256"), nome)
