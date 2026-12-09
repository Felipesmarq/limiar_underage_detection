"""Laço de treino (spec 004, R8; ADR 0012): épocas fixas e a melhor época pelo erro de validação."""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass, field

import numpy as np
import torch

from limiar.config import ExperimentConfig
from limiar.data.dataset import EmbeddingSet
from limiar.models.multitask import MultiAgeNet, median_age
from limiar.training.losses import MultiAgeLoss
from limiar.training.sampling import balanced_weights, epoch_indices

# 1 thread: com matrizes deste tamanho, 4 threads deixam cada passo ~4x mais lento (5,8 ms
# contra 25,9 ms por batch de 100). O paralelismo vem de treinar seeds em processos separados.
TORCH_NUM_THREADS = 1


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(TORCH_NUM_THREADS)
    torch.use_deterministic_algorithms(True)


@dataclass
class TrainResult:
    model: MultiAgeNet
    best_epoch: int
    epochs_run: int
    best_val_loss: float  # loss de validação na melhor época
    best_val_error: float = float("nan")  # critério de seleção (validation_error)
    history: list[dict[str, float]] = field(default_factory=list)


def validation_error(
    age_logits: torch.Tensor, minor_logits: torch.Tensor, ages: torch.Tensor, heads: tuple[int, ...]
) -> float:
    """Erro de validação do código dos autores (`lib/training.py`; ADR 0012).

    MAE da idade, decidida pela mediana da distribuição prevista, mais a soma das taxas
    de erro 0/1 de cada cabeça no limiar 0,5. Pesos 1; sem gap (vale para todas as idades).
    """
    err = (median_age(age_logits) - ages.float()).abs().mean()
    for j, T in enumerate(heads):
        pred_minor = minor_logits[:, j] > 0  # sigmoid > 0,5
        err = err + (pred_minor != (ages < T)).float().mean()
    return float(err)


def _tensors(ds: EmbeddingSet) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.from_numpy(np.ascontiguousarray(ds.X, dtype=np.float32)), torch.from_numpy(
        ds.age.astype(np.int64)
    )


def train(cfg: ExperimentConfig, train_set: EmbeddingSet, val_set: EmbeddingSet) -> TrainResult:
    if train_set.backbone != cfg.backbone or val_set.backbone != cfg.backbone:
        raise ValueError(
            f"backbone dos dados ({train_set.backbone}) difere do da configuração ({cfg.backbone})"
        )
    seed_everything(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    X_tr, a_tr = _tensors(train_set)
    X_va, a_va = _tensors(val_set)
    model = MultiAgeNet.from_config(cfg, dim=train_set.dim)
    loss_fn = MultiAgeLoss(cfg, train_ages=train_set.age)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    weights = balanced_weights(train_set.age, cfg.sampling_epsilon) if cfg.resample else None

    best_err, best_loss, best_state, best_epoch = float("inf"), float("nan"), None, 0
    history: list[dict[str, float]] = []
    epoch = 0
    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        idx = torch.from_numpy(epoch_indices(len(X_tr), rng, weights))
        running, n_batches = 0.0, 0
        for start in range(0, len(idx), cfg.batch_size):
            b = idx[start : start + cfg.batch_size]
            age_logits, minor_logits = model(X_tr[b])
            loss = loss_fn(age_logits, minor_logits, a_tr[b]).total
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            running += loss.detach().item()
            n_batches += 1

        model.eval()
        with torch.no_grad():
            age_logits, minor_logits = model(X_va)
            val_loss = float(loss_fn(age_logits, minor_logits, a_va).total)
            val_err = validation_error(age_logits, minor_logits, a_va, cfg.heads)
        history.append(
            {"epoch": epoch, "train_loss": running / n_batches, "val_loss": val_loss, "val_error": val_err}
        )

        # Como no código dos autores: `<=` (empate fica com a época mais recente) e parada
        # só quando passam mais de `patience` épocas sem melhora.
        if val_err <= best_err:
            best_err, best_loss, best_epoch = val_err, val_loss, epoch
            best_state = copy.deepcopy(model.state_dict())
        elif epoch - best_epoch > cfg.patience:
            break

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    return TrainResult(model, best_epoch, epoch, best_loss, best_err, history)
