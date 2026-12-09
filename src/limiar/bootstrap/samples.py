"""Uma linha de ml.bootstrap_sample (contracts/db/01_schema.sql)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

COLUMNS = (
    "sample_id",
    "dataset",
    "subject_id",
    "age",
    "gender",
    "race",
    "split",
    "fold",
    "file_path",
    "face_detector",
    "face_score",
)


@dataclass(frozen=True)
class Sample:
    sample_id: str
    dataset: str  # utkface | fgnet
    subject_id: str | None
    age: int
    gender: int | None
    race: int | None
    file_path: str  # relativo a data/
    face_detector: str  # precropped | yunet
    face_score: float | None
    split: str | None = None
    fold: int | None = None

    def with_split(self, split: str, fold: int | None = None) -> Sample:
        return replace(self, split=split, fold=fold)

    def row(self) -> dict:
        d = asdict(self)
        return {c: d[c] for c in COLUMNS}
