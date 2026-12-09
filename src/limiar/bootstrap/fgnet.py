"""FG-NET: rótulos pelo nome do arquivo e recorte com YuNet (spec 001, R8, R9)."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import cv2

from limiar.bootstrap.faces import FaceDetector, square_crop
from limiar.bootstrap.samples import Sample

# <pessoa:3>A<idade:2>[letra].jpg — a caixa varia entre as cópias públicas.
_NAME = re.compile(r"^(\d{3})a(\d{2})([a-z]?)$", re.IGNORECASE)
_EXTS = {".jpg", ".jpeg"}
JPEG_QUALITY = 95


def parse_name(filename: str) -> tuple[str, int, str] | str:
    """(subject_id, idade, nome canônico) ou o motivo do descarte."""
    p = Path(filename)
    if p.suffix.lower() not in _EXTS:
        return "extensao_invalida"
    m = _NAME.match(p.stem)
    if not m:
        return "nome_invalido"
    subject, age, letter = m[1], int(m[2]), m[3].lower()
    return subject, age, f"{subject}A{age:02d}{letter}"


def collect(
    root: Path, data_root: Path, out_dir: Path, detector: FaceDetector
) -> tuple[list[Sample], Counter]:
    """Recorta os rostos para `out_dir` e devolve as amostras válidas e os descartes."""
    out_dir.mkdir(parents=True, exist_ok=True)
    discards: Counter = Counter()
    seen: set[str] = set()
    samples: list[Sample] = []
    files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in _EXTS)
    for path in files:
        parsed = parse_name(path.name)
        if isinstance(parsed, str):
            discards[parsed] += 1
            continue
        subject, age, canonical = parsed
        sample_id = f"fgnet:{canonical}"
        if sample_id in seen:
            discards["duplicado"] += 1
            continue
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            discards["ilegivel"] += 1
            continue
        detections = detector.detect(image)
        if not detections:
            discards["sem_rosto"] += 1
            continue
        best = max(detections, key=lambda d: d.score)
        out = out_dir / f"{canonical}.jpg"
        if not cv2.imwrite(str(out), square_crop(image, best), [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]):
            raise OSError(f"falha ao gravar {out}")
        seen.add(sample_id)
        samples.append(
            Sample(
                sample_id=sample_id,
                dataset="fgnet",
                subject_id=subject,
                age=age,
                gender=None,
                race=None,
                file_path=out.resolve().relative_to(data_root).as_posix(),
                face_detector="yunet",
                face_score=round(best.score, 6),
            )
        )
    return samples, discards
