"""python -m limiar.eda [--manifest data/processed/manifest.csv] [--out reports/figuras/eda]"""

from __future__ import annotations

import argparse
from pathlib import Path

from limiar.eda.figures import generate_all
from limiar.settings import REPO_ROOT, data_dir


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Gera as figuras e tabelas da EDA (spec 001).")
    ap.add_argument("--manifest", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "reports" / "figuras" / "eda")
    args = ap.parse_args(argv)
    manifest = args.manifest or data_dir() / "processed" / "manifest.csv"
    if not manifest.is_file():
        raise SystemExit(f"manifesto não encontrado: {manifest}. Rode antes: python -m limiar.bootstrap.run")
    for p in generate_all(manifest, args.out):
        print(p)


if __name__ == "__main__":
    main()
