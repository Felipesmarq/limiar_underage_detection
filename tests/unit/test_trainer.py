from dataclasses import replace

import pytest

import torch

from limiar.config import CONFIGS
from limiar.training.trainer import train


def test_same_seed_same_result(small_data):
    """CA3: mesma seed e mesmos dados dão o mesmo modelo."""
    cfg = replace(CONFIGS["F"], max_epochs=4)
    tr, va = small_data.subset("train"), small_data.subset("val")
    a, b = train(cfg, tr, va), train(cfg, tr, va)
    assert a.history == b.history
    for (ka, va_), (kb, vb) in zip(a.model.state_dict().items(), b.model.state_dict().items()):
        assert ka == kb and torch.equal(va_, vb)


def test_ties_keep_latest_epoch_like_the_authors(small_data):
    """Com lr 0 o erro de validação não muda: o `<=` dos autores fica com a última época."""
    cfg = replace(CONFIGS["F"], lr=0.0, max_epochs=3)
    r = train(cfg, small_data.subset("train"), small_data.subset("val"))
    assert r.epochs_run == 3 and r.best_epoch == 3
    assert len({h["val_error"] for h in r.history}) == 1


def test_runs_all_epochs_and_restores_best(small_data):
    """Paciência maior que o número de épocas: roda todas e restaura a de menor erro de validação."""
    r = train(replace(CONFIGS["F"], max_epochs=20), small_data.subset("train"), small_data.subset("val"))
    assert r.epochs_run == 20
    best = min(h["val_error"] for h in r.history)
    assert r.best_val_error == best
    assert r.history[r.best_epoch - 1]["val_error"] == best


def test_focal_and_ws_configs_train(small_data):
    for name in ("F-focal", "D", "m0"):
        r = train(replace(CONFIGS[name], max_epochs=2), small_data.subset("train"), small_data.subset("val"))
        assert r.epochs_run == 2


def test_validation_error_definition():
    from limiar.training.trainer import validation_error

    ages = torch.tensor([10, 20])
    age_logits = torch.full((2, 102), -1e4)
    age_logits[0, 12] = 0  # mediana 12 → erro 2
    age_logits[1, 20] = 0  # mediana 20 → erro 0
    minor = torch.tensor([[5.0], [5.0]])  # prevê "menor de 18" para os dois: erra o de 20 anos
    assert validation_error(age_logits, minor, ages, (18,)) == pytest.approx(1.0 + 0.5)


def test_patience_rule_like_the_authors(small_data):
    """Para quando a época atual passa da melhor em mais de `patience` (regra de lib/training.py)."""
    cfg = replace(CONFIGS["F"], lr=1e-2, max_epochs=60, patience=3)  # lr alto: piora logo e para cedo
    r = train(cfg, small_data.subset("train"), small_data.subset("val"))
    assert r.epochs_run < 60
    assert r.epochs_run - r.best_epoch == cfg.patience + 1
    errs = [h["val_error"] for h in r.history]
    assert all(e > r.best_val_error for e in errs[r.best_epoch:])
