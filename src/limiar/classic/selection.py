"""Regra de seleção para a otimização (spec 003, R9), fixada antes dos resultados."""

from __future__ import annotations

from dataclasses import dataclass

from limiar.classic.models import BASELINE
from limiar.classic.validation import GREATER_IS_BETTER

TOP_K = 2


@dataclass(frozen=True)
class Candidate:
    family: str
    primary: float  # média do k-fold da métrica principal
    support: float  # média do k-fold da métrica de apoio (desempate)


def select_for_optimization(task: str, candidates: list[Candidate], k: int = TOP_K) -> list[str]:
    """Os k melhores não lineares; empate na principal é desfeito pela de apoio.

    `idade`: menor MAE, depois menor RMSE. `menor18`: maior F2, depois maior PR-AUC.
    """
    sign = -1.0 if GREATER_IS_BETTER[task] else 1.0
    pool = [c for c in candidates if c.family != BASELINE]
    pool.sort(key=lambda c: (sign * c.primary, sign * c.support, c.family))
    return [c.family for c in pool[:k]]
