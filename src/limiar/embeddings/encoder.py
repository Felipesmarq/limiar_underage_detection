"""Codificador de imagem congelado (FaRL ou CLIP ViT-B/16), usado no bootstrap e no edge.

Spec 002, R1–R5 e R9. Só a torre de imagem do CLIP ViT-B/16 com QuickGELU é instanciada.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from open_clip.constants import OPENAI_DATASET_MEAN, OPENAI_DATASET_STD
from open_clip.model import CLIPVisionCfg, _build_vision_tower
from PIL import Image, ImageOps
from torch import nn
from torchvision import transforms

from limiar.embeddings.weights import WeightsSpec, ensure_weights, load_manifest

BACKBONES = ("farl-vit-b16", "clip-vit-b16")
EMBED_DIM = 512
IMAGE_SIZE = 224
VIT_B16 = CLIPVisionCfg(layers=12, width=768, patch_size=16, image_size=IMAGE_SIZE)
DEFAULT_THREADS = 4


def build_vision_tower(cfg: CLIPVisionCfg = VIT_B16, embed_dim: int = EMBED_DIM) -> nn.Module:
    """Torre de imagem do CLIP com QuickGELU (ativação dos pesos da OpenAI e do FaRL)."""
    return _build_vision_tower(embed_dim, cfg, quick_gelu=True)


def visual_state_dict(checkpoint: dict, state_dict_key: str | None) -> dict[str, torch.Tensor]:
    """Extrai as chaves `visual.*` de um checkpoint no formato do CLIP da OpenAI/open_clip."""
    sd = checkpoint
    if state_dict_key:
        if state_dict_key not in checkpoint:
            raise KeyError(f"checkpoint sem a chave '{state_dict_key}'")
        sd = checkpoint[state_dict_key]
    out = {}
    for k, v in sd.items():
        k = k.removeprefix("module.")
        if k.startswith("visual."):
            out[k.removeprefix("visual.")] = v
    if not out:
        raise KeyError("checkpoint sem chaves 'visual.*'")
    return out


# O checkpoint do FaRL traz, dentro de `visual.*`, a cabeça de masked image modeling usada
# só no pré-treino. Ela não faz parte do encoder de imagem e é descartada; qualquer outra
# chave inesperada, ou chave da torre que falte, continua sendo erro.
PRETRAINING_ONLY_PREFIXES = ("mask_token", "lm_transformer.", "ln_lm.", "lm_head.")


def drop_pretraining_keys(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {k: v for k, v in sd.items() if not k.startswith(PRETRAINING_ONLY_PREFIXES)}


def load_vision_tower(
    weights_path: Path, state_dict_key: str | None, cfg: CLIPVisionCfg = VIT_B16
) -> nn.Module:
    checkpoint = torch.load(weights_path, map_location="cpu", weights_only=True)
    tower = build_vision_tower(cfg)
    tower.load_state_dict(drop_pretraining_keys(visual_state_dict(checkpoint, state_dict_key)), strict=True)
    return tower


def make_preprocess(image_size: int = IMAGE_SIZE) -> transforms.Compose:
    """Igual ao transform de validação do CLIP: lado menor -> 224 (bicúbico), crop central, normalização."""
    return transforms.Compose(
        [
            transforms.Resize(image_size, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(OPENAI_DATASET_MEAN, OPENAI_DATASET_STD),
        ]
    )


def to_rgb(image: Image.Image) -> Image.Image:
    return ImageOps.exif_transpose(image).convert("RGB")


@dataclass
class ImageEncoder:
    """Codificador congelado: imagens PIL -> embeddings (n, 512) float32 L2-normalizados."""

    name: str
    weights_sha256: str
    model: nn.Module
    image_size: int = IMAGE_SIZE
    threads: int = DEFAULT_THREADS
    embedding_dim: int = EMBED_DIM

    def __post_init__(self) -> None:
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self._preprocess = make_preprocess(self.image_size)

    @torch.no_grad()
    def encode(self, images: list[Image.Image]) -> np.ndarray:
        if not images:
            return np.zeros((0, self.embedding_dim), dtype=np.float32)
        torch.set_num_threads(self.threads)
        batch = torch.stack([self._preprocess(to_rgb(im)) for im in images])
        feats = self.model(batch)
        feats = feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        return feats.numpy().astype(np.float32, copy=False)


def load_encoder(
    backbone: str,
    models_dir: Path | None = None,
    download: bool = True,
    threads: int = DEFAULT_THREADS,
    manifest: dict[str, WeightsSpec] | None = None,
    vision_cfg: CLIPVisionCfg = VIT_B16,
) -> ImageEncoder:
    """Garante os pesos (download + SHA-256) e monta o codificador. `vision_cfg` só muda em testes."""
    if backbone not in BACKBONES:
        raise ValueError(f"backbone desconhecido: {backbone} (use {', '.join(BACKBONES)})")
    spec = (manifest or load_manifest())[backbone]
    path, sha = ensure_weights(spec, models_dir, download=download)
    torch.set_num_threads(threads)
    tower = load_vision_tower(path, spec.state_dict_key, vision_cfg)
    return ImageEncoder(name=backbone, weights_sha256=sha, model=tower, threads=threads)
