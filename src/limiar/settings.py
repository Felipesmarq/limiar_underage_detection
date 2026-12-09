"""Configuração por variáveis de ambiente, com padrões que batem com o docker-compose.yml.

- `LIMIAR_DATA_DIR`: raiz do volume de dados (padrão: `<repo>/data`). Todo `file_path`
  gravado no banco é relativo a ela (contracts/db/01_schema.sql, ml.bootstrap_sample).
- `LIMIAR_DATABASE_URL`: banco da aplicação (padrão: o Postgres do compose em localhost).
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATABASE_URL = "postgresql://limiar:limiar-dev@localhost:5432/limiar"


def data_dir() -> Path:
    return Path(os.environ.get("LIMIAR_DATA_DIR", REPO_ROOT / "data")).resolve()


def database_url() -> str:
    return os.environ.get("LIMIAR_DATABASE_URL", DEFAULT_DATABASE_URL)


def resolve_data_path(relative: str | Path) -> Path:
    """Caminho absoluto de um `file_path` do banco. Recusa caminhos que escapem do volume."""
    root = data_dir()
    p = (root / relative).resolve()
    if root != p and root not in p.parents:
        raise ValueError(f"caminho fora do volume de dados: {relative}")
    return p


def relative_data_path(path: Path) -> str:
    """Inverso de `resolve_data_path`: caminho relativo à raiz, com '/' (portável)."""
    return Path(path).resolve().relative_to(data_dir()).as_posix()
