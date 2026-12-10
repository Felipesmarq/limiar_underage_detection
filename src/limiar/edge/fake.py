"""Encoder falso para testes: vetores L2-normalizados e determinísticos por imagem."""

from __future__ import annotations

import hashlib

import numpy as np


class FakeEncoder:
    embedding_dim = 512

    def __init__(self, name: str = "farl-vit-b16", weights_sha256: str = "f" * 64):
        self.name, self.weights_sha256 = name, weights_sha256

    def encode(self, images) -> np.ndarray:
        out = []
        for im in images:
            seed = int(hashlib.sha256(np.asarray(im).tobytes()).hexdigest()[:8], 16)
            v = np.random.default_rng(seed).normal(size=self.embedding_dim)
            out.append(v / np.linalg.norm(v))
        return np.asarray(out, dtype=np.float32)
