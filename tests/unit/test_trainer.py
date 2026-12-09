from dataclasses import replace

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


def test_patience_stops_early(small_data):
    cfg = replace(CONFIGS["F"], lr=0.0, patience=2)  # loss de validação nunca melhora
    r = train(cfg, small_data.subset("train"), small_data.subset("val"))
    assert r.best_epoch == 1 and r.epochs_run == 3


def test_focal_and_ws_configs_train(small_data):
    for name in ("F-focal", "D", "m0"):
        r = train(replace(CONFIGS[name], max_epochs=2), small_data.subset("train"), small_data.subset("val"))
        assert r.epochs_run == 2
