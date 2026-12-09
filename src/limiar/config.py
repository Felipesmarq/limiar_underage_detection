"""Configurações dos experimentos da spec 004 (tabela R13) e constantes do paper.

Referências: specs/004-multitarefa-paper/spec.md, docs/paper/metodo.md, ADR 0011.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Literal

Backbone = Literal["farl-vit-b16", "clip-vit-b16"]
Trunk = Literal["ind", "ws"]
GapMode = Literal["relative", "none"]
HeadLoss = Literal["bce", "focal"]

EMBEDDING_DIM = 512
N_AGE_CLASSES = 102  # idades 0..101 (Eq. 3 do paper)
MAX_AGE_CLASS = N_AGE_CLASSES - 1

PAPER_HEADS: tuple[int, ...] = (12, 15, 18, 21)
ALL_HEADS: tuple[int, ...] = (12, 13, 15, 16, 18, 21)  # + contribuição a)

# Gap relativo (Eq. 9 do paper; 13 e 16 copiam os vizinhos, ADR 0011).
# A cabeça T ignora, só no treino, as idades a com T + g_minus <= a < T + g_plus.
RELATIVE_GAP: dict[int, tuple[int, int]] = {
    12: (-2, 2),
    13: (-2, 2),
    15: (-2, 3),
    16: (-2, 3),
    18: (-3, 3),
    21: (-3, 4),
}

SEEDS: tuple[int, ...] = (42, 43, 44, 45, 46)
TARGET_RECALL = 0.99  # ponto de operação (constituição, Art. 4; ADR 0006)


@dataclass(frozen=True)
class ExperimentConfig:
    """Uma configuração de treino. Imutável: variações saem de `replace`."""

    name: str
    experiment: str
    backbone: Backbone = "farl-vit-b16"
    trunk: Trunk = "ind"
    hidden: int = 256
    heads: tuple[int, ...] = PAPER_HEADS
    resample: bool = True
    gap: GapMode = "relative"
    head_loss: HeadLoss = "bce"
    focal_gamma: float = 2.0
    # Otimização do código dos autores (ADR 0012): Adam lr 1e-4, batch 100, melhor época pelo
    # erro de validação, paciência 50. Máximo de 300 épocas decidido pela validação (ADR 0013).
    lr: float = 1e-4
    batch_size: int = 100
    max_epochs: int = 300
    patience: int = 50
    weight_decay: float = 0.0
    sampling_epsilon: float = 10.0  # peso da faixa = 1/(n + ε), age_equalized_weights dos autores
    seed: int = 42

    def __post_init__(self) -> None:
        if tuple(sorted(set(self.heads))) != self.heads:
            raise ValueError(f"heads deve ser crescente e sem repetição: {self.heads}")
        unknown = set(self.heads) - set(ALL_HEADS)
        if unknown:
            raise ValueError(f"cabeças desconhecidas: {sorted(unknown)}")
        if self.trunk == "ind" and self.hidden <= 0:
            raise ValueError("hidden deve ser positivo no tronco ind")
        if self.batch_size <= 0 or self.max_epochs <= 0 or self.patience <= 0:
            raise ValueError("batch_size, max_epochs e patience devem ser positivos")

    @property
    def age_only(self) -> bool:
        return not self.heads

    def gap_for(self, threshold: int) -> tuple[int, int] | None:
        return RELATIVE_GAP[threshold] if self.gap == "relative" else None

    def with_seed(self, seed: int) -> ExperimentConfig:
        return replace(self, seed=seed)

    def to_params(self) -> dict[str, str | int | float | bool]:
        """Parâmetros planos para o MLflow."""
        params = asdict(self)
        params["heads"] = ",".join(map(str, self.heads)) or "none"
        return params


def _cfg(name: str, experiment: str, **kw) -> ExperimentConfig:
    return ExperimentConfig(name=name, experiment=experiment, **kw)


# Tabela R13 da spec 004. Mudar esta tabela depois de ver resultados exige ADR (R15).
CONFIGS: dict[str, ExperimentConfig] = {
    c.name: c
    for c in (
        _cfg("m0", "04-multitarefa", heads=(), resample=False, gap="none"),
        _cfg("D", "04-multitarefa", trunk="ws", gap="none"),
        _cfg("F", "04-multitarefa"),
        _cfg("F-sem-gap", "04-multitarefa", gap="none"),
        _cfg("F-sem-reamostragem", "04-multitarefa", resample=False),
        _cfg("F-focal", "04-multitarefa", head_loss="focal"),
        _cfg("F6", "05-cabecas-13-16", heads=ALL_HEADS),
        _cfg("F-clip", "06-backbone-clip", backbone="clip-vit-b16"),
        _cfg("F6-clip", "06-backbone-clip", backbone="clip-vit-b16", heads=ALL_HEADS),
    )
}

EXPERIMENTS: dict[str, tuple[str, ...]] = {}
for _c in CONFIGS.values():
    EXPERIMENTS.setdefault(_c.experiment, ())
    EXPERIMENTS[_c.experiment] += (_c.name,)
