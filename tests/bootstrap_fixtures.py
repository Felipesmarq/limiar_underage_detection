"""Datasets em miniatura (UTKFace e FG-NET) para os testes da spec 001. Imagens de ruído, sem rostos."""

from __future__ import annotations

import io
import tarfile
import zipfile
from pathlib import Path

import cv2
import numpy as np

from limiar.bootstrap.faces import Detection
from limiar.data.synthetic import sample_ages

MALFORMED_UTK = [
    "39_1_20170116174525125.jpg.chip.jpg",  # sem etnia (caso conhecido do UTKFace)
    "61_1_20170109142408075.jpg.chip.jpg",
    "61_1_20170109150557335.jpg.chip.jpg",
]
OUT_OF_RANGE_UTK = ["30_0_7_20170101000000001.jpg.chip.jpg", "130_0_1_20170101000000002.jpg.chip.jpg"]


def _jpeg(shape, seed: int, black: bool = False) -> bytes:
    rng = np.random.default_rng(seed)
    img = np.zeros(shape, np.uint8) if black else rng.integers(30, 220, size=shape, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def utk_names(n: int, seed: int = 0) -> list[str]:
    rng = np.random.default_rng(seed)
    ages = sample_ages(n, rng)
    return [f"{a}_{rng.integers(0, 2)}_{rng.integers(0, 5)}_2017{i:013d}.jpg.chip.jpg" for i, a in enumerate(ages)]


def make_utk_archive(raw: Path, n: int = 300) -> list[str]:
    names = utk_names(n) + MALFORMED_UTK + OUT_OF_RANGE_UTK
    raw.mkdir(parents=True, exist_ok=True)
    with tarfile.open(raw / "UTKFace.tar.gz", "w:gz") as tf:
        for i, name in enumerate(names):
            data = _jpeg((40, 40, 3), i)
            info = tarfile.TarInfo(f"UTKFace/{name}")
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return names


FGNET_FILES = (
    [f"{s:03d}A{a:02d}.JPG" for s in range(1, 6) for a in (2, 9, 15, 21)]
    + ["001A10a.JPG", "006A33.jpg"]  # sufixo de letra; 006A33 é preta (sem rosto)
    + ["leiame.jpg"]  # nome inválido
)


def make_fgnet_archive(raw: Path) -> None:
    raw.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(raw / "FGNET.zip", "w") as zf:
        for i, name in enumerate(FGNET_FILES):
            gray = i % 3 == 0
            shape = (120, 90) if gray else (120, 90, 3)
            zf.writestr(f"FGNET/images/{name}", _jpeg(shape, 1000 + i, black=name.startswith("006A33")))


class FakeDetector:
    """Uma caixa central em imagens com conteúdo; nenhuma em imagens pretas."""

    name = "yunet"

    def detect(self, image_bgr):
        if image_bgr.max() == 0:
            return []
        h, w = image_bgr.shape[:2]
        return [Detection(w * 0.3, h * 0.3, w * 0.4, h * 0.4, 0.87), Detection(0, 0, 5, 5, 0.55)]


TEST_SOURCES = {
    "utkface": {"arquivo": "UTKFace.tar.gz", "pasta": "UTKFace", "sha256": None, "origem": "teste"},
    "fgnet": {"arquivo": "FGNET.zip", "pasta": "FGNET", "sha256": None, "origem": "teste"},
    "yunet": {"arquivo": "yunet.onnx", "url": "http://invalido", "sha256": None, "origem": "teste"},
}
