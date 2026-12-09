"""Laço de treino com early stopping na loss de validação (spec 004, R8)."""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass, field

import numpy as np
import torch

from limiar.config import ExperimentConfig
from limiar.data.dataset import EmbeddingSet
from limiar.models.multitask import MultiAgeNet
from limiar.training.losses import MultiAgeLoss
from limiar.training.sampling import balanced_weights, epoch_indices

TORCH_NUM_THREADS = 4  # fixo: o número de threads pode mudar os últimos dígitos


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
    best_val_loss: float
    history: list[dict[str, float]] = field(default_factory=list)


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
    weights = balanced_weights(train_set.age) if cfg.resample else None

    best_loss, best_state, best_epoch, wait = float("inf"), None, 0, 0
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
            val_loss = float(loss_fn(*model(X_va), a_va).total)
        history.append({"epoch": epoch, "train_loss": running / n_batches, "val_loss": val_loss})

        if val_loss < best_loss - 1e-6:
            best_loss, best_epoch, wait = val_loss, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= cfg.patience:
                break

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    return TrainResult(model, best_epoch, epoch, best_loss, history)
