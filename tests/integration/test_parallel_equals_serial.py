"""Treinar em paralelo (processos, 1 thread cada) dá exatamente o mesmo que em série."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from limiar.config import CONFIGS
from limiar.data.synthetic import make_synthetic
from limiar.experiments.lopo import run_lopo
from limiar.experiments.run import train_seeds

pytestmark = pytest.mark.slow


def test_seeds_parallel_equals_serial():
    data = make_synthetic(n=1500, seed=4, n_external=150, n_subjects=6)
    cfgs = [replace(CONFIGS[n], max_epochs=3).with_seed(s) for n in ("F", "m0") for s in (42, 43)]
    serial = train_seeds(cfgs, data, workers=1)
    parallel = train_seeds(cfgs, data, workers=2)
    for a, b in zip(serial, parallel):
        assert (a.cfg.name, a.cfg.seed) == (b.cfg.name, b.cfg.seed)
        assert a.metrics.keys() == b.metrics.keys()
        for k in a.metrics:
            if k != "train.seconds":
                assert a.metrics[k] == b.metrics[k] or (np.isnan(a.metrics[k]) and np.isnan(b.metrics[k])), k
        for k in a.state_dict:
            assert torch.equal(a.state_dict[k], b.state_dict[k]), k


def test_lopo_parallel_equals_serial():
    data = make_synthetic(n=600, seed=2, n_external=150, n_subjects=10)
    cfg = replace(CONFIGS["F"], max_epochs=3).with_seed(42)
    a = run_lopo(cfg, data, workers=1)
    b = run_lopo(cfg, data, workers=3)
    assert a.n_people == b.n_people == 10 and a.fallbacks == b.fallbacks
    for k in a.metrics:
        assert a.metrics[k] == b.metrics[k] or (np.isnan(a.metrics[k]) and np.isnan(b.metrics[k])), k
