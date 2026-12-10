"""Manifesto CSV e upsert em ml.bootstrap_sample (spec 001, R11, R12)."""

from __future__ import annotations

import csv
import os
import tempfile
from pathlib import Path

from limiar.bootstrap.samples import COLUMNS, Sample
from limiar.db import connect

_UPSERT = (
    f"INSERT INTO ml.bootstrap_sample ({', '.join(COLUMNS)}) "
    f"VALUES ({', '.join(['%s'] * len(COLUMNS))}) "
    "ON CONFLICT (sample_id) DO UPDATE SET "
    + ", ".join(f"{c} = EXCLUDED.{c}" for c in COLUMNS if c != "sample_id")
)


def write_manifest(samples: list[Sample], path: Path) -> Path:
    """Escrita atômica: arquivo temporário na mesma pasta e `os.replace`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".manifest-", suffix=".csv")
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS)
            w.writeheader()
            for s in sorted(samples, key=lambda s: s.sample_id):
                w.writerow({k: ("" if v is None else v) for k, v in s.row().items()})
        # mkstemp cria com 0600; o edge-sim lê o manifesto com outro usuário (volume só leitura).
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return path


def upsert_samples(samples: list[Sample], database_url: str | None = None) -> int:
    rows = [tuple(s.row()[c] for c in COLUMNS) for s in samples]
    with connect(database_url) as conn, conn.cursor() as cur:
        cur.executemany(_UPSERT, rows)
    return len(rows)
