"""Losses do paper: entropia cruzada de idade + BCE/focal por cabeça com age gap.

Spec 004, R3, R5 e R6; docs/paper/metodo.md, seção 2.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from limiar.config import MAX_AGE_CLASS, ExperimentConfig


def gap_mask(ages: torch.Tensor, threshold: int, gap: tuple[int, int] | None) -> torch.Tensor:
    """Itens que entram na loss da cabeça T. Com gap (g-, g+), ficam de fora as idades
    a com T + g- <= a < T + g+ (ADR 0011)."""
    if gap is None:
        return torch.ones_like(ages, dtype=torch.bool)
    lo, hi = threshold + gap[0], threshold + gap[1]
    return (ages < lo) | (ages >= hi)


def minor_target(ages: torch.Tensor, threshold: int) -> torch.Tensor:
    """Classe positiva = menor de T (Eq. 8)."""
    return (ages < threshold).float()


@dataclass(frozen=True)
class ClassWeights:
    """Pesos por classe da focal (Eq. 6). (1, 1) = sem reponderação."""

    pos: float = 1.0
    neg: float = 1.0


def alpha_eq6(ages: np.ndarray, threshold: int, gap: tuple[int, int] | None) -> ClassWeights:
    """Eq. 6: a classe minoritária recebe sqrt(N_maior / N_menor) e a majoritária o inverso.
    Contado sobre os itens que sobram depois do gap."""
    a = torch.as_tensor(ages)
    keep = gap_mask(a, threshold, gap)
    n_pos = int((a[keep] < threshold).sum())
    n_neg = int(keep.sum()) - n_pos
    if n_pos == 0 or n_neg == 0:
        return ClassWeights()
    r = float(np.sqrt(max(n_pos, n_neg) / min(n_pos, n_neg)))
    return ClassWeights(pos=r, neg=1 / r) if n_pos < n_neg else ClassWeights(pos=1 / r, neg=r)


def focal_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    gamma: float = 0.0,
    weights: ClassWeights = ClassWeights(),
) -> torch.Tensor:
    """Focal por item (Eq. 5), estável numericamente. Com gamma=0 e pesos 1 é a BCE."""
    log_p = F.logsigmoid(logits)
    log_not_p = F.logsigmoid(-logits)
    p = torch.exp(log_p)
    pos = -weights.pos * (1 - p) ** gamma * target * log_p
    neg = -weights.neg * p**gamma * (1 - target) * log_not_p
    return pos + neg


@dataclass
class LossParts:
    total: torch.Tensor
    age: torch.Tensor
    heads: dict[int, torch.Tensor]


class MultiAgeLoss:
    """L = CE_idade + soma_T L_T (pesos 1; ADR 0011)."""

    def __init__(self, cfg: ExperimentConfig, train_ages: np.ndarray | None = None):
        self.cfg = cfg
        self.gaps = {T: cfg.gap_for(T) for T in cfg.heads}
        self.gamma = cfg.focal_gamma if cfg.head_loss == "focal" else 0.0
        self.weights: dict[int, ClassWeights] = {T: ClassWeights() for T in cfg.heads}
        if cfg.head_loss == "focal":
            if train_ages is None:
                raise ValueError("a focal precisa das idades de treino para o α da Eq. 6")
            self.weights = {T: alpha_eq6(train_ages, T, self.gaps[T]) for T in cfg.heads}
        # Tudo das cabeças em vetores (H,), para calcular as H losses numa operação só.
        heads = cfg.heads
        inf = float("inf")
        self._T = torch.tensor(heads, dtype=torch.long)
        self._gap_lo = torch.tensor([T + g[0] if (g := self.gaps[T]) else inf for T in heads])
        self._gap_hi = torch.tensor([T + g[1] if (g := self.gaps[T]) else inf for T in heads])
        self._w_pos = torch.tensor([self.weights[T].pos for T in heads])
        self._w_neg = torch.tensor([self.weights[T].neg for T in heads])

    def __call__(
        self, age_logits: torch.Tensor, minor_logits: torch.Tensor, ages: torch.Tensor
    ) -> LossParts:
        age_loss = F.cross_entropy(age_logits, ages.clamp(max=MAX_AGE_CLASS).long())
        if not self.cfg.heads:
            return LossParts(total=age_loss, age=age_loss, heads={})
        a = ages[:, None]
        # Fora do gap: a < T + g- ou a >= T + g+ (sem gap, lo = +inf deixa todos válidos).
        valid = ((a < self._gap_lo) | (a >= self._gap_hi)).float()
        target = (a < self._T).float()
        log_p, log_not_p = F.logsigmoid(minor_logits), F.logsigmoid(-minor_logits)
        if self.gamma:
            p = torch.exp(log_p)
            per_item = (-self._w_pos * (1 - p) ** self.gamma * target * log_p
                        - self._w_neg * p**self.gamma * (1 - target) * log_not_p)
        else:  # BCE (com pesos 1 fora da ablação focal)
            per_item = -self._w_pos * target * log_p - self._w_neg * (1 - target) * log_not_p
        # Média sobre os itens válidos de cada cabeça; 0 quando a cabeça não tem nenhum.
        per_head = (per_item * valid).sum(0) / valid.sum(0).clamp(min=1.0)
        head_losses = {T: per_head[j] for j, T in enumerate(self.cfg.heads)}
        return LossParts(total=age_loss + per_head.sum(), age=age_loss, heads=head_losses)
