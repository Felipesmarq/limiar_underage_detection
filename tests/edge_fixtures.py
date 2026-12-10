"""Volume de dados de teste para o edge: imagens 200×200 de ruído no split stream e o manifesto."""

from pathlib import Path

import cv2
import numpy as np

from limiar.bootstrap.samples import Sample
from limiar.bootstrap.store import write_manifest


def make_stream_volume(root: Path, n: int = 12) -> Path:
    rng = np.random.default_rng(0)
    imgs = root / "interim" / "utkface" / "UTKFace"
    imgs.mkdir(parents=True)
    samples = []
    for i in range(n):
        age = int(rng.integers(1, 80))
        name = f"{age}_0_0_2017{i:013d}.jpg.chip.jpg"
        cv2.imwrite(str(imgs / name), rng.integers(30, 220, (200, 200, 3), dtype=np.uint8))
        samples.append(Sample(f"utkface:{name[:-13]}", "utkface", None, age, 0, 0,
                              f"interim/utkface/UTKFace/{name}", "precropped", None, "stream"))
    samples.append(Sample("utkface:treino", "utkface", None, 30, 0, 0, "x.jpg", "precropped", None, "train", 0))
    return write_manifest(samples, root / "processed" / "manifest.csv")
