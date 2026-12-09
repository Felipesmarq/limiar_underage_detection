"""UTKFace Aligned & Cropped: rótulos pelo nome do arquivo (spec 001, R4, R5)."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from limiar.bootstrap.samples import Sample

# <idade>_<gênero>_<etnia>_<datahora>.jpg.chip.jpg
_NAME = re.compile(r"^(\d{1,3})_(\d)_(\d)_(\d+)\.jpg\.chip\.jpg$", re.IGNORECASE)


@dataclass(frozen=True)
class ParsedName:
    age: int
    gender: int
    race: int
    stem: str


def parse_name(filename: str) -> ParsedName | str:
    """Devolve os rótulos ou o motivo do descarte."""
    m = _NAME.match(filename)
    if not m:
        return "nome_invalido"
    age, gender, race = int(m[1]), int(m[2]), int(m[3])
    if not 0 <= age <= 120:
        return "idade_fora_do_intervalo"
    if gender not in (0, 1):
        return "genero_invalido"
    if not 0 <= race <= 4:
        return "etnia_invalida"
    return ParsedName(age, gender, race, f"{m[1]}_{m[2]}_{m[3]}_{m[4]}")


def collect(root: Path, data_root: Path) -> tuple[list[Sample], Counter]:
    """Lista as amostras válidas sob `root` (busca recursiva) e conta os descartes."""
    discards: Counter = Counter()
    seen: set[str] = set()
    samples: list[Sample] = []
    for path in sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() == ".jpg"):
        parsed = parse_name(path.name)
        if isinstance(parsed, str):
            discards[parsed] += 1
            continue
        sample_id = f"utkface:{parsed.stem}"
        if sample_id in seen:
            discards["duplicado"] += 1
            continue
        seen.add(sample_id)
        samples.append(
            Sample(
                sample_id=sample_id,
                dataset="utkface",
                subject_id=None,
                age=parsed.age,
                gender=parsed.gender,
                race=parsed.race,
                file_path=path.resolve().relative_to(data_root).as_posix(),
                face_detector="precropped",
                face_score=None,
            )
        )
    return samples, discards
