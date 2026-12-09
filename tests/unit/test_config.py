import pytest

from limiar.config import ALL_HEADS, CONFIGS, EXPERIMENTS, PAPER_HEADS, ExperimentConfig

# Tabela R13 da spec 004: nome -> (experimento, backbone, tronco, cabeças, reamostragem, gap, loss)
R13 = {
    "m0": ("04-multitarefa", "farl-vit-b16", "ind", (), False, "none", "bce"),
    "D": ("04-multitarefa", "farl-vit-b16", "ws", PAPER_HEADS, True, "none", "bce"),
    "F": ("04-multitarefa", "farl-vit-b16", "ind", PAPER_HEADS, True, "relative", "bce"),
    "F-sem-gap": ("04-multitarefa", "farl-vit-b16", "ind", PAPER_HEADS, True, "none", "bce"),
    "F-sem-reamostragem": ("04-multitarefa", "farl-vit-b16", "ind", PAPER_HEADS, False, "relative", "bce"),
    "F-focal": ("04-multitarefa", "farl-vit-b16", "ind", PAPER_HEADS, True, "relative", "focal"),
    "F6": ("05-cabecas-13-16", "farl-vit-b16", "ind", ALL_HEADS, True, "relative", "bce"),
    "F-clip": ("06-backbone-clip", "clip-vit-b16", "ind", PAPER_HEADS, True, "relative", "bce"),
    "F6-clip": ("06-backbone-clip", "clip-vit-b16", "ind", ALL_HEADS, True, "relative", "bce"),
}


def test_configs_match_spec_table():
    assert set(CONFIGS) == set(R13)
    for name, expected in R13.items():
        c = CONFIGS[name]
        assert (c.experiment, c.backbone, c.trunk, c.heads, c.resample, c.gap, c.head_loss) == expected, name
        # ADR 0012 (código dos autores) e ADR 0013 (máximo de épocas pela validação)
        assert (c.hidden, c.lr, c.batch_size, c.max_epochs, c.patience, c.weight_decay, c.sampling_epsilon) == (
            256, 1e-4, 100, 300, 50, 0.0, 10.0
        )


def test_experiments_group_configs():
    assert EXPERIMENTS["04-multitarefa"] == ("m0", "D", "F", "F-sem-gap", "F-sem-reamostragem", "F-focal")
    assert set(EXPERIMENTS) == {"04-multitarefa", "05-cabecas-13-16", "06-backbone-clip"}


def test_age_only_and_params():
    assert CONFIGS["m0"].age_only and not CONFIGS["F"].age_only
    assert CONFIGS["m0"].to_params()["heads"] == "none"
    assert CONFIGS["F6"].to_params()["heads"] == "12,13,15,16,18,21"
    assert CONFIGS["F"].with_seed(43).seed == 43


@pytest.mark.parametrize("heads", [(18, 12), (12, 12), (14,)])
def test_invalid_heads_rejected(heads):
    with pytest.raises(ValueError):
        ExperimentConfig(name="x", experiment="x", heads=heads)
