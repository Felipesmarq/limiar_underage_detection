"""Detecção e recorte de rosto (spec 001, R9). O detector é plugável para os testes."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

CROP_MARGIN = 0.25  # de cada lado: lado do recorte = maior lado da caixa × 1,5
SCORE_THRESHOLD = 0.5


@dataclass(frozen=True)
class Detection:
    x: float
    y: float
    w: float
    h: float
    score: float


class FaceDetector(Protocol):
    name: str

    def detect(self, image_bgr: np.ndarray) -> list[Detection]: ...


class YuNetDetector:
    """YuNet do OpenCV (`cv2.FaceDetectorYN`)."""

    name = "yunet"

    def __init__(self, model_path: Path, score_threshold: float = SCORE_THRESHOLD):
        self._det = cv2.FaceDetectorYN.create(str(model_path), "", (320, 320), score_threshold, 0.3, 50)

    def detect(self, image_bgr: np.ndarray) -> list[Detection]:
        h, w = image_bgr.shape[:2]
        self._det.setInputSize((w, h))
        _, faces = self._det.detect(image_bgr)
        if faces is None:
            return []
        # Cada linha: x, y, w, h, 5 pontos (10 valores), score.
        return [Detection(float(f[0]), float(f[1]), float(f[2]), float(f[3]), float(f[14])) for f in faces]


def square_crop(image: np.ndarray, det: Detection, margin: float = CROP_MARGIN) -> np.ndarray:
    """Recorte quadrado centrado na caixa, com a borda replicada se passar da imagem."""
    H, W = image.shape[:2]
    side = int(round(max(det.w, det.h) * (1 + 2 * margin)))
    side = max(side, 1)
    cx, cy = det.x + det.w / 2, det.y + det.h / 2
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    x1, y1 = x0 + side, y0 + side
    pad = max(0, -x0, -y0, x1 - W, y1 - H)
    if pad:
        image = cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        x0, y0, x1, y1 = x0 + pad, y0 + pad, x1 + pad, y1 + pad
    return image[y0:y1, x0:x1].copy()
