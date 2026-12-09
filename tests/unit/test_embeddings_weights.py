"""Spec 002: CA4 (download e verificação de SHA-256), com URLs file://."""

import hashlib

import pytest

from limiar.embeddings.weights import WeightsError, WeightsSpec, ensure_weights, load_manifest


def _remote(tmp_path, content=b"pesos falsos"):
    src = tmp_path / "remote" / "w.pth"
    src.parent.mkdir(exist_ok=True)
    src.write_bytes(content)
    return src, hashlib.sha256(content).hexdigest()


def test_manifest_has_both_backbones():
    m = load_manifest()
    assert set(m) == {"farl-vit-b16", "clip-vit-b16"}
    assert m["farl-vit-b16"].file == "FaRL-Base-Patch16-LAIONFace20M-ep16.pth"
    assert m["farl-vit-b16"].state_dict_key == "state_dict"
    for spec in m.values():
        assert spec.sha256 is None or len(spec.sha256) == 64


def test_download_and_matching_hash(tmp_path):
    src, sha = _remote(tmp_path)
    path, observed = ensure_weights(WeightsSpec("farl-vit-b16", "w.pth", src.as_uri(), sha, None), tmp_path / "m")
    assert observed == sha and path.read_bytes() == src.read_bytes()
    assert not (tmp_path / "m" / "w.pth.part").exists()


def test_wrong_hash_discards_download(tmp_path):
    src, _ = _remote(tmp_path)
    spec = WeightsSpec("farl-vit-b16", "w.pth", src.as_uri(), "0" * 64, None)
    with pytest.raises(WeightsError, match="não confere"):
        ensure_weights(spec, tmp_path / "m")
    assert not (tmp_path / "m" / "w.pth").exists()


def test_unconfirmed_hash_is_pinned_locally_then_enforced(tmp_path):
    src, sha = _remote(tmp_path)
    spec = WeightsSpec("clip-vit-b16", "w.pth", src.as_uri(), None, None)
    path, observed = ensure_weights(spec, tmp_path / "m")
    sidecar = tmp_path / "m" / "w.pth.sha256"
    assert observed == sha and sidecar.read_text().split()[0] == sha
    assert ensure_weights(spec, tmp_path / "m")[1] == sha  # segunda execução confere
    path.write_bytes(b"pesos trocados")
    with pytest.raises(WeightsError, match="sha256"):
        ensure_weights(spec, tmp_path / "m")
    assert path.exists()  # arquivo pré-existente não é apagado


def test_missing_without_download(tmp_path):
    with pytest.raises(WeightsError, match="ausentes"):
        ensure_weights(WeightsSpec("farl-vit-b16", "w.pth", "file:///nao/existe", None, None), tmp_path, download=False)
