"""Bootstrap do dataset (spec 001): data/raw/ → recortes, splits, manifesto, relatório e banco.

Uso:
    python -m limiar.bootstrap.run [--data-dir DIR] [--database-url URL] [--no-db]

Sai com código 2 e uma mensagem do que fazer quando uma fonte falta ou tem hash errado.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from limiar.bootstrap import archives, fgnet, utkface
from limiar.bootstrap.faces import FaceDetector, YuNetDetector
from limiar.bootstrap.samples import Sample
from limiar.bootstrap.sources import SourceCheck, SourceError, ensure_model, load_sources, locate_dataset
from limiar.bootstrap.splits import assign_splits
from limiar.bootstrap.store import upsert_samples, write_manifest
from limiar.provenance import git_commit
from limiar.settings import data_dir

log = logging.getLogger("limiar.bootstrap")


def _dataset_root(raw: Path, interim: Path, nome: str, spec: dict) -> tuple[Path, SourceCheck]:
    location, check = locate_dataset(raw, nome, spec)
    if location.is_dir():
        return location, check
    return archives.extract(location, interim / nome, check.sha256_observado), check


def bootstrap(
    data_root: Path | None = None,
    database_url: str | None = None,
    use_db: bool = True,
    detector: FaceDetector | None = None,
    sources: dict | None = None,
) -> dict:
    root = (data_root or data_dir()).resolve()
    raw, interim, processed, models = root / "raw", root / "interim", root / "processed", root / "models"
    sources = sources or load_sources()
    timings: dict[str, float] = {}
    checks: list[SourceCheck] = []

    t = time.perf_counter()
    utk_root, check = _dataset_root(raw, interim, "utkface", sources["utkface"])
    checks.append(check)
    fg_root, check = _dataset_root(raw, interim, "fgnet", sources["fgnet"])
    checks.append(check)
    timings["fontes_s"] = time.perf_counter() - t

    t = time.perf_counter()
    utk, utk_discards = utkface.collect(utk_root, root)
    if not utk:
        raise SourceError(f"nenhuma imagem válida do UTKFace em {utk_root}")
    split, fold = assign_splits([s.sample_id for s in utk], np.array([s.age for s in utk]))
    utk = [s.with_split(sp, int(f) if f >= 0 else None) for s, sp, f in zip(utk, split, fold)]
    timings["utkface_s"] = time.perf_counter() - t

    t = time.perf_counter()
    if detector is None:
        model_path, check = ensure_model(models, "yunet", sources["yunet"])
        checks.append(check)
        detector = YuNetDetector(model_path)
    fg, fg_discards = fgnet.collect(fg_root, root, processed / "fgnet", detector)
    if not fg:
        raise SourceError(f"nenhuma imagem válida do FG-NET em {fg_root}")
    fg = [s.with_split("external_test") for s in fg]
    timings["fgnet_s"] = time.perf_counter() - t

    samples: list[Sample] = utk + fg
    write_manifest(samples, processed / "manifest.csv")
    if use_db:
        t = time.perf_counter()
        upsert_samples(samples, database_url)
        timings["banco_s"] = time.perf_counter() - t

    counts = Counter((s.dataset, s.split) for s in samples)
    report = {
        "gerado_em": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "commit": git_commit(),
        "fontes": [asdict(c) for c in checks],
        "contagens": {f"{d}/{sp}": n for (d, sp), n in sorted(counts.items())},
        "total": len(samples),
        "descartes": {"utkface": dict(utk_discards), "fgnet": dict(fg_discards)},
        "fgnet_pessoas": len({s.subject_id for s in fg}),
        "banco": bool(use_db),
        "tempos_s": {k: round(v, 2) for k, v in timings.items()},
    }
    (processed / "bootstrap_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, help="raiz do volume de dados (padrão: LIMIAR_DATA_DIR ou ./data)")
    ap.add_argument("--database-url", help="padrão: LIMIAR_DATABASE_URL ou o Postgres do compose")
    ap.add_argument("--no-db", action="store_true", help="gera manifesto e relatório sem gravar no banco")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    try:
        report = bootstrap(args.data_dir, args.database_url, use_db=not args.no_db)
    except SourceError as e:
        log.error("%s", e)
        return 2
    print(json.dumps({k: report[k] for k in ("contagens", "descartes", "fgnet_pessoas", "tempos_s")}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
