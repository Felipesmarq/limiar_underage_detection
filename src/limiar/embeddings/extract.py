"""Extração em lote: ml.bootstrap_sample -> ml.bootstrap_embedding, com cache por hash.

Uso:
    python -m limiar.embeddings.extract --backbone farl-vit-b16 [--limit N] [--batch-size 32]
    python -m limiar.embeddings.extract --backbone farl-vit-b16 --benchmark 500   # não grava

Spec 002, R10–R15. Amostras com embedding do mesmo `weights_sha256` são puladas; hash
diferente substitui a linha; commit por lote (uma queda perde no máximo um lote).
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from dataclasses import dataclass, field
from typing import Protocol, Sequence

import numpy as np
import psycopg
from PIL import Image

from limiar.settings import database_url, resolve_data_path

log = logging.getLogger(__name__)

PENDING_SQL = """
SELECT s.sample_id, s.file_path
FROM ml.bootstrap_sample s
LEFT JOIN ml.bootstrap_embedding e
       ON e.sample_id = s.sample_id AND e.backbone = %(backbone)s
WHERE (e.sample_id IS NULL OR e.weights_sha256 <> %(sha)s)
  AND (%(include_stream)s OR s.split <> 'stream')
ORDER BY s.sample_id
"""

UPSERT_SQL = """
INSERT INTO ml.bootstrap_embedding (sample_id, backbone, weights_sha256, embedding_dim, embedding)
VALUES (%s, %s, %s, %s, %s::real[])
ON CONFLICT (sample_id, backbone) DO UPDATE
SET weights_sha256 = EXCLUDED.weights_sha256,
    embedding_dim  = EXCLUDED.embedding_dim,
    embedding      = EXCLUDED.embedding,
    extracted_at   = now()
"""


class Encoder(Protocol):
    name: str
    weights_sha256: str
    embedding_dim: int

    def encode(self, images: list[Image.Image]) -> np.ndarray: ...


@dataclass
class ExtractionSummary:
    pending: int = 0
    extracted: int = 0
    failed: list[tuple[str, str]] = field(default_factory=list)  # (sample_id, motivo)
    seconds: float = 0.0

    @property
    def images_per_second(self) -> float:
        return self.extracted / self.seconds if self.seconds > 0 else float("nan")


def pending_samples(
    conn: psycopg.Connection, backbone: str, weights_sha256: str, include_stream: bool = False,
    limit: int | None = None,
) -> list[tuple[str, str]]:
    sql = PENDING_SQL + (" LIMIT %(limit)s" if limit else "")
    params = {"backbone": backbone, "sha": weights_sha256, "include_stream": include_stream, "limit": limit}
    return [(r[0], r[1]) for r in conn.execute(sql, params).fetchall()]


def _load_images(rows: Sequence[tuple[str, str]], summary: ExtractionSummary):
    ok_ids, images = [], []
    for sample_id, file_path in rows:
        try:
            with Image.open(resolve_data_path(file_path)) as im:
                im.load()
                images.append(im.copy())
            ok_ids.append(sample_id)
        except Exception as exc:  # arquivo ausente, corrompido ou caminho inválido (R12)
            summary.failed.append((sample_id, f"{type(exc).__name__}: {exc}"))
            log.error("falha ao ler %s: %s", sample_id, exc)
    return ok_ids, images


def _check_embeddings(E: np.ndarray, n: int, dim: int) -> None:
    if E.shape != (n, dim):
        raise ValueError(f"encoder devolveu {E.shape}, esperado {(n, dim)}")
    norms = np.linalg.norm(E, axis=1)
    if not np.all(np.abs(norms - 1) < 1e-3):  # mesma regra do ingestor (contracts/mqtt)
        raise ValueError("encoder devolveu vetores não normalizados")


def run_extraction(
    encoder: Encoder,
    url: str | None = None,
    batch_size: int = 32,
    limit: int | None = None,
    include_stream: bool = False,
    write: bool = True,
    progress_every: int = 10,
) -> ExtractionSummary:
    summary = ExtractionSummary()
    with psycopg.connect(url or database_url()) as conn:
        rows = pending_samples(conn, encoder.name, encoder.weights_sha256, include_stream, limit)
        summary.pending = len(rows)
        log.info("%d amostras pendentes para %s (pesos %s…)", len(rows), encoder.name, encoder.weights_sha256[:12])
        t0 = time.perf_counter()
        for b, start in enumerate(range(0, len(rows), batch_size), 1):
            ids, images = _load_images(rows[start : start + batch_size], summary)
            if not ids:
                continue
            E = encoder.encode(images)
            _check_embeddings(E, len(ids), encoder.embedding_dim)
            if write:
                with conn.cursor() as cur:
                    cur.executemany(
                        UPSERT_SQL,
                        [
                            (sid, encoder.name, encoder.weights_sha256, encoder.embedding_dim, vec.tolist())
                            for sid, vec in zip(ids, E)
                        ],
                    )
                conn.commit()
            summary.extracted += len(ids)
            summary.seconds = time.perf_counter() - t0
            if b % progress_every == 0:
                log.info(
                    "%d/%d (%.1f imagens/s)", summary.extracted + len(summary.failed), len(rows),
                    summary.images_per_second,
                )
        summary.seconds = time.perf_counter() - t0
    return summary


def main(argv: list[str] | None = None) -> int:
    from limiar.embeddings.encoder import BACKBONES, DEFAULT_THREADS, load_encoder

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backbone", required=True, choices=BACKBONES)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--threads", type=int, default=DEFAULT_THREADS)
    ap.add_argument("--include-stream", action="store_true", help="extrai também o split stream")
    ap.add_argument("--database-url", default=None, help="padrão: LIMIAR_DATABASE_URL")
    ap.add_argument("--benchmark", type=int, metavar="N", help="codifica N imagens sem gravar")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    encoder = load_encoder(args.backbone, threads=args.threads)
    if args.benchmark:
        with psycopg.connect(args.database_url or database_url()) as conn:
            total = len(pending_samples(conn, encoder.name, encoder.weights_sha256, args.include_stream))
        s = run_extraction(
            encoder, args.database_url, args.batch_size, args.benchmark, args.include_stream, write=False
        )
        rate = s.images_per_second
        projected = f"~{total / rate / 60:.0f} min projetados" if rate > 0 else "sem projeção"
        print(
            f"benchmark {encoder.name}: {s.extracted} imagens em {s.seconds:.1f} s = {rate:.2f} imagens/s "
            f"({args.threads} threads, lote {args.batch_size}); {total} pendentes -> {projected}"
        )
        return 1 if s.failed else 0

    s = run_extraction(encoder, args.database_url, args.batch_size, args.limit, args.include_stream)
    print(
        f"{encoder.name}: {s.extracted} extraídas, {len(s.failed)} falhas, "
        f"{s.seconds:.1f} s ({s.images_per_second:.2f} imagens/s)"
    )
    for sid, reason in s.failed[:20]:
        print(f"  falha: {sid}: {reason}")
    if len(s.failed) > 20:
        print(f"  … e mais {len(s.failed) - 20}")
    return 1 if s.failed else 0


if __name__ == "__main__":
    sys.exit(main())
