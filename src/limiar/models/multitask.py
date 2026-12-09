"""MLP multitarefa do paper (modelos 0, D e F) sobre embeddings congelados.

Tronco (Eq. 1 e 2), cabeça de idade com softmax de 102 classes (Eq. 3) e uma
logística por limiar T, com p_T = P(idade < T) (Eq. 4 e 8). Ver docs/paper/metodo.md.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from limiar.config import EMBEDDING_DIM, N_AGE_CLASSES, ExperimentConfig

_AGES = torch.arange(N_AGE_CLASSES, dtype=torch.float32)


class WeightSharingTrunk(nn.Module):
    """Eq. 1: a mesma camada d×d aplicada duas vezes, ReLU depois de cada uma."""

    def __init__(self, dim: int):
        super().__init__()
        self.layer = nn.Linear(dim, dim)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.layer(torch.relu(self.layer(z))))


def make_trunk(kind: str, dim: int, hidden: int) -> nn.Module:
    if kind == "ws":
        return WeightSharingTrunk(dim)
    if kind == "ind":  # Eq. 2: d -> m -> d
        return nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, dim), nn.ReLU())
    raise ValueError(f"tronco desconhecido: {kind}")


class MultiAgeNet(nn.Module):
    def __init__(
        self,
        dim: int = EMBEDDING_DIM,
        trunk: str = "ind",
        hidden: int = 256,
        heads: tuple[int, ...] = (),
    ):
        super().__init__()
        self.heads = tuple(heads)
        self.trunk = make_trunk(trunk, dim, hidden)
        self.age_head = nn.Linear(dim, N_AGE_CLASSES)
        # Uma logística independente por limiar (w_T, b_T); empilhadas numa só camada.
        self.minor_heads = nn.Linear(dim, len(self.heads)) if self.heads else None

    @classmethod
    def from_config(cls, cfg: ExperimentConfig, dim: int = EMBEDDING_DIM) -> MultiAgeNet:
        return cls(dim=dim, trunk=cfg.trunk, hidden=cfg.hidden, heads=cfg.heads)

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Devolve (logits de idade (n, 102), logits de menoridade (n, n_cabeças))."""
        o = self.trunk(z)
        age_logits = self.age_head(o)
        if self.minor_heads is None:
            minor_logits = age_logits.new_zeros((len(z), 0))
        else:
            minor_logits = self.minor_heads(o)
        return age_logits, minor_logits


def expected_age(age_logits: torch.Tensor) -> torch.Tensor:
    """Idade predita = valor esperado da distribuição (Eq. 3)."""
    return torch.softmax(age_logits, dim=1) @ _AGES.to(age_logits.device)


def median_age(age_logits: torch.Tensor) -> torch.Tensor:
    """Mediana da distribuição prevista: a decisão ótima para o custo |a - â|, que o código
    dos autores usa no erro de validação (ADR 0012)."""
    cdf = torch.cumsum(torch.softmax(age_logits, dim=1), dim=1)
    return (cdf < 0.5).sum(dim=1).float()


@dataclass(frozen=True)
class Predictions:
    predicted_age: np.ndarray  # (n,)
    minor_prob: dict[int, np.ndarray]  # T -> P(idade < T), (n,)


@torch.no_grad()
def predict(model: MultiAgeNet, X: np.ndarray, heads: tuple[int, ...] | None = None) -> Predictions:
    """Predições em numpy.

    Para o modelo só de idade (sem cabeças), P(idade < T) vem da distribuição de idade:
    soma de p(a) para a < T (spec 004, R9, decisão secundária). `heads` escolhe os T.
    """
    model.eval()
    age_logits, minor_logits = model(torch.from_numpy(np.asarray(X, dtype=np.float32)))
    out_heads = tuple(heads) if heads is not None else model.heads
    probs: dict[int, np.ndarray] = {}
    if model.heads:
        sig = torch.sigmoid(minor_logits).numpy()
        for T in out_heads:
            probs[T] = sig[:, model.heads.index(T)]
    else:
        age_p = torch.softmax(age_logits, dim=1).numpy()
        for T in out_heads:
            probs[T] = age_p[:, :T].sum(axis=1)
    return Predictions(predicted_age=expected_age(age_logits).numpy(), minor_prob=probs)
