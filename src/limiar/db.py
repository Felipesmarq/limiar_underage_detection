"""Acesso ao banco da aplicação (contracts/db/). psycopg 3, conexões curtas."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import psycopg

from limiar.settings import database_url


@contextmanager
def connect(url: str | None = None) -> Iterator[psycopg.Connection]:
    """Conexão com commit ao sair sem erro e rollback se houver exceção."""
    with psycopg.connect(url or database_url()) as conn:
        yield conn
