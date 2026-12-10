"""Imagens do split `stream`, fatias por totem e preparo do rosto (spec 005, R3 e R4)."""

from __future__ import annotations

import csv
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from limiar import SEED
from limiar.settings import resolve_data_path


@dataclass(frozen=True)
class Frame:
    sample_id: str
    dataset: str
    age: int
    file_path: str  # relativo a data/


@dataclass(frozen=True)
class PreparedFace:
    image: Image.Image  # RGB, já recortado
    face: dict  # {"detector", "score", "bbox_norm"} do contrato
    detect_ms: float


def load_stream(manifest: Path) -> list[Frame]:
    """Amostras do split `stream` do manifesto da spec 001, em ordem de sample_id."""
    with open(manifest, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "stream"]
    if not rows:
        raise ValueError(f"o manifesto {manifest} não tem amostras do split stream")
    frames = [Frame(r["sample_id"], r["dataset"], int(r["age"]), r["file_path"]) for r in rows]
    return sorted(frames, key=lambda fr: fr.sample_id)


def shard(frames: list[Frame], n_totems: int, seed: int = SEED) -> list[list[Frame]]:
    """Fatias disjuntas: rodízio sobre uma permutação fixa (R3)."""
    if n_totems < 1:
        raise ValueError("n_totems precisa ser >= 1")
    perm = np.random.default_rng(seed).permutation(len(frames))
    return [[frames[j] for j in perm[i::n_totems]] for i in range(n_totems)]


class FacePreparer:
    """`precropped`: usa o recorte como está. `yunet`: detecta e recorta como no FG-NET (spec 001)."""

    def __init__(self, mode: str = "precropped", detector=None):
        if mode not in ("precropped", "yunet"):
            raise ValueError(f"modo de rosto desconhecido: {mode}")
        self.mode = mode
        self.detector = detector
        if mode == "yunet" and detector is None:
            from limiar.bootstrap.faces import YuNetDetector
            from limiar.bootstrap.sources import load_sources
            from limiar.settings import data_dir

            model = data_dir() / "models" / load_sources()["yunet"]["arquivo"]
            if not model.is_file():
                raise FileNotFoundError(f"pesos do YuNet ausentes em {model} (rode o bootstrap da spec 001)")
            self.detector = YuNetDetector(model)

    def __call__(self, frame: Frame) -> PreparedFace | None:
        path = resolve_data_path(frame.file_path)
        if self.mode == "precropped":
            with Image.open(path) as im:
                img = im.convert("RGB")
            return PreparedFace(img, {"detector": "precropped", "score": 1.0, "bbox_norm": [0.0, 0.0, 1.0, 1.0]}, 0.0)

        import cv2

        from limiar.bootstrap.faces import square_crop

        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            return None
        t0 = time.perf_counter()
        dets = self.detector.detect(bgr)
        detect_ms = (time.perf_counter() - t0) * 1000
        if not dets:
            return None
        best = max(dets, key=lambda d: d.score)
        H, W = bgr.shape[:2]
        clip = lambda v: float(min(1.0, max(0.0, v)))  # noqa: E731
        bbox = [clip(best.x / W), clip(best.y / H), clip(best.w / W), clip(best.h / H)]
        crop = cv2.cvtColor(square_crop(bgr, best), cv2.COLOR_BGR2RGB)
        face = {"detector": "yunet", "score": clip(best.score), "bbox_norm": bbox}
        return PreparedFace(Image.fromarray(crop), face, detect_ms)
