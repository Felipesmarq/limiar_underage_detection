"""Pesos dos backbones: manifesto, download e verificação de SHA-256 (spec 002, R6–R9)."""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from limiar.settings import data_dir

log = logging.getLogger(__name__)

MANIFEST_PATH = Path(__file__).with_name("weights.json")
_CHUNK = 1 << 20


class WeightsError(RuntimeError):
    pass


@dataclass(frozen=True)
class WeightsSpec:
    backbone: str
    file: str
    url: str
    sha256: str | None  # None = "a confirmar"
    state_dict_key: str | None


def load_manifest(path: Path = MANIFEST_PATH) -> dict[str, WeightsSpec]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {
        name: WeightsSpec(
            backbone=name,
            file=entry["file"],
            url=entry["url"],
            sha256=entry.get("sha256"),
            state_dict_key=entry.get("state_dict_key"),
        )
        for name, entry in raw.items()
        if not name.startswith("_")
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(_CHUNK):
            h.update(chunk)
    return h.hexdigest()


def models_dir() -> Path:
    return data_dir() / "models"


def _download(url: str, dest: Path) -> None:
    part = dest.with_name(dest.name + ".part")
    part.parent.mkdir(parents=True, exist_ok=True)
    log.info("baixando %s -> %s", url, dest)
    try:
        with urllib.request.urlopen(url) as resp, open(part, "wb") as out:  # noqa: S310 (URL do manifesto)
            shutil.copyfileobj(resp, out, _CHUNK)
    except Exception:
        part.unlink(missing_ok=True)
        raise
    part.replace(dest)


def ensure_weights(spec: WeightsSpec, directory: Path | None = None, download: bool = True) -> tuple[Path, str]:
    """Garante o arquivo de pesos e devolve (caminho, sha256 observado).

    - Manifesto com hash: o arquivo tem de conferir; se não conferir e acabou de ser
      baixado, é apagado. Arquivo pré-existente divergente também é erro (não é apagado).
    - Manifesto sem hash ("a confirmar"): o primeiro hash observado vira o esperado
      local (`<arquivo>.sha256`) e é cobrado nas execuções seguintes.
    """
    directory = Path(directory) if directory is not None else models_dir()
    path = directory / spec.file
    downloaded = False
    if not path.exists():
        if not download:
            raise WeightsError(f"pesos ausentes: {path} (download desativado)")
        _download(spec.url, path)
        downloaded = True

    observed = sha256_file(path)
    sidecar = path.with_name(path.name + ".sha256")
    expected = spec.sha256 or (sidecar.read_text().split()[0] if sidecar.exists() else None)

    if expected is None:
        sidecar.write_text(f"{observed}  {spec.file}\n")
        log.warning(
            "SHA-256 de %s ainda 'a confirmar' no manifesto; hash observado %s gravado em %s. "
            "Leve-o para src/limiar/embeddings/weights.json.",
            spec.backbone, observed, sidecar,
        )
        return path, observed

    if observed != expected.lower():
        if downloaded:
            path.unlink(missing_ok=True)
        origem = "manifesto" if spec.sha256 else str(sidecar)
        raise WeightsError(
            f"SHA-256 de {path.name} não confere com o {origem}: esperado {expected}, obtido {observed}"
        )
    return path, observed
