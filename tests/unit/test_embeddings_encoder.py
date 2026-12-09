"""Spec 002: CA1–CA3 (codificador), sem baixar pesos reais."""

import numpy as np
import pytest
import torch
from open_clip.model import CLIPVisionCfg
from PIL import Image

from limiar.embeddings.encoder import (
    ImageEncoder,
    build_vision_tower,
    load_encoder,
    load_vision_tower,
    visual_state_dict,
)
from limiar.embeddings.weights import WeightsSpec, sha256_file

TINY = CLIPVisionCfg(layers=2, width=64, patch_size=16, image_size=224)


def tiny_tower(seed=0):
    torch.manual_seed(seed)
    return build_vision_tower(TINY)


def images():
    rng = np.random.default_rng(0)
    return [
        Image.fromarray(rng.integers(0, 255, (200, 200, 3), dtype=np.uint8)),  # UTKFace
        Image.fromarray(rng.integers(0, 255, (310, 260), dtype=np.uint8), mode="L"),  # FG-NET cinza
        Image.fromarray(rng.integers(0, 255, (120, 400, 4), dtype=np.uint8), mode="RGBA"),
    ]


def test_ca1_shape_dtype_and_unit_norm():
    enc = ImageEncoder(name="farl-vit-b16", weights_sha256="a" * 64, model=tiny_tower())
    E = enc.encode(images())
    assert E.shape == (3, 512) and E.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(E, axis=1), 1.0, atol=1e-3)
    assert enc.encode([]).shape == (0, 512)


def test_ca1_real_vit_b16_architecture_random_init():
    torch.manual_seed(0)
    tower = build_vision_tower()
    assert sum(p.numel() for p in tower.parameters()) == 86_192_640
    E = ImageEncoder(name="clip-vit-b16", weights_sha256="b" * 64, model=tower).encode(images()[:2])
    assert E.shape == (2, 512)
    np.testing.assert_allclose(np.linalg.norm(E, axis=1), 1.0, atol=1e-3)


def test_ca2_deterministic():
    enc = ImageEncoder(name="farl-vit-b16", weights_sha256="a" * 64, model=tiny_tower())
    np.testing.assert_array_equal(enc.encode(images()), enc.encode(images()))


def _openai_style_checkpoint(tower, prefix="", wrap="state_dict"):
    sd = {f"{prefix}visual.{k}": v.clone() for k, v in tower.state_dict().items()}
    sd[f"{prefix}token_embedding.weight"] = torch.zeros(3, 4)  # torre de texto: ignorada
    sd[f"{prefix}logit_scale"] = torch.tensor(1.0)
    return {wrap: sd, "epoch": 16} if wrap else sd


@pytest.mark.parametrize("prefix,wrap", [("", "state_dict"), ("module.", "state_dict"), ("", None)])
def test_ca3_loads_openai_format_visual_weights(tmp_path, prefix, wrap):
    src = tiny_tower(seed=1)
    path = tmp_path / "ckpt.pth"
    torch.save(_openai_style_checkpoint(src, prefix, wrap), path)
    loaded = load_vision_tower(path, wrap, TINY)
    for (k, a), (_, b) in zip(src.state_dict().items(), loaded.state_dict().items()):
        assert torch.equal(a, b), k


def test_ca3_missing_visual_key_is_error(tmp_path):
    ckpt = _openai_style_checkpoint(tiny_tower())
    del ckpt["state_dict"]["visual.proj"]
    torch.save(ckpt, tmp_path / "x.pth")
    with pytest.raises(RuntimeError, match="proj"):
        load_vision_tower(tmp_path / "x.pth", "state_dict", TINY)


def test_ca3_checkpoint_without_visual_keys():
    with pytest.raises(KeyError):
        visual_state_dict({"state_dict": {"token_embedding.weight": torch.zeros(1)}}, "state_dict")


def test_load_encoder_end_to_end_with_file_url(tmp_path):
    src = tiny_tower(seed=2)
    remote = tmp_path / "remote" / "farl.pth"
    remote.parent.mkdir()
    torch.save(_openai_style_checkpoint(src), remote)
    manifest = {
        "farl-vit-b16": WeightsSpec("farl-vit-b16", "farl.pth", remote.as_uri(), sha256_file(remote), "state_dict")
    }
    enc = load_encoder("farl-vit-b16", models_dir=tmp_path / "models", manifest=manifest, vision_cfg=TINY)
    assert enc.weights_sha256 == sha256_file(remote) and (tmp_path / "models" / "farl.pth").exists()
    assert enc.encode(images()[:1]).shape == (1, 512)


def test_unknown_backbone():
    with pytest.raises(ValueError):
        load_encoder("resnet50")


def test_farl_pretraining_keys_are_dropped_but_unknown_keys_still_fail(tmp_path):
    """O checkpoint do FaRL traz a cabeça de masked image modeling em visual.*; só ela é descartada."""
    import pytest

    from limiar.embeddings.encoder import load_vision_tower

    sd = {f"visual.{k}": v for k, v in tiny_tower().state_dict().items()}
    extras = {"visual.mask_token": torch.zeros(64), "visual.lm_head.weight": torch.zeros(3, 64), "visual.ln_lm.bias": torch.zeros(64)}
    torch.save({"state_dict": {**sd, **extras}}, tmp_path / "farl.pth")
    load_vision_tower(tmp_path / "farl.pth", "state_dict", TINY)  # não levanta
    torch.save({"state_dict": {**sd, "visual.outra_coisa": torch.zeros(1)}}, tmp_path / "ruim.pth")
    with pytest.raises(RuntimeError, match="outra_coisa"):
        load_vision_tower(tmp_path / "ruim.pth", "state_dict", TINY)
