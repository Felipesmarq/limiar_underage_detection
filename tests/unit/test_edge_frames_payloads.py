"""Spec 005, CA1 e CA2."""

import json
from datetime import datetime, timezone

import numpy as np
import pytest

from bootstrap_fixtures import FakeDetector
from edge_fixtures import make_stream_volume
from limiar.edge.fake import FakeEncoder
from limiar.edge.frames import FacePreparer, Frame, load_stream, shard
from limiar.edge.payloads import device_status, embedding_event, utc_iso
from limiar.ingestor.validation import DeviceStatus, EmbeddingEvent, validate


@pytest.fixture()
def volume(tmp_path, monkeypatch):
    monkeypatch.setenv("LIMIAR_DATA_DIR", str(tmp_path))
    return make_stream_volume(tmp_path)


def test_shards_are_disjoint_complete_and_deterministic():
    frames = [Frame(f"s{i}", "utkface", i, f"{i}.jpg") for i in range(101)]
    a, b = shard(frames, 3), shard(frames, 3)
    ids = [[f.sample_id for f in s] for s in a]
    assert ids == [[f.sample_id for f in s] for s in b]
    flat = [x for s in ids for x in s]
    assert sorted(flat) == sorted(f.sample_id for f in frames) and len(flat) == len(set(flat))
    assert max(map(len, a)) - min(map(len, a)) <= 1


def test_load_stream_only_stream_split(volume):
    frames = load_stream(volume)
    assert len(frames) == 12 and all(f.sample_id != "utkface:treino" for f in frames)


def test_preparers(volume):
    f = load_stream(volume)[0]
    p = FacePreparer("precropped")(f)
    assert p.image.mode == "RGB" and p.face == {"detector": "precropped", "score": 1.0, "bbox_norm": [0.0, 0.0, 1.0, 1.0]}
    y = FacePreparer("yunet", detector=FakeDetector())(f)
    assert y.face["detector"] == "yunet" and all(0 <= v <= 1 for v in y.face["bbox_norm"])
    assert y.image.size == (120, 120)  # 80 px × 1,5 (margem da spec 001)


def test_payloads_pass_the_ingestor_validation(volume):
    f = load_stream(volume)[0]
    p = FacePreparer("precropped")(f)
    emb = FakeEncoder().encode([p.image])[0]
    for frame in (f, None):
        ev = embedding_event("totem-01", emb, "farl-vit-b16", "f" * 64, p.face,
                             datetime.now(timezone.utc), 0.0, 12.3, frame)
        r = validate("limiar/v1/devices/totem-01/embeddings", json.dumps(ev).encode())
        assert isinstance(r, EmbeddingEvent), r
    assert ev.get("evaluation_label") is None
    ev = embedding_event("totem-01", emb, "farl-vit-b16", "f" * 64, p.face, datetime.now(timezone.utc), 0, 1, f)
    assert ev["evaluation_label"] == {"age": f.age, "source_dataset": "utkface", "sample_id": f.sample_id}
    assert abs(np.linalg.norm(ev["embedding"]) - 1) < 1e-5
    for st in (device_status("totem-01", "online", "Totem simulado 01", 12.0, 3, 1, 0.5),
               device_status("totem-01", "offline")):
        assert isinstance(validate("limiar/v1/devices/totem-01/status", json.dumps(st).encode()), DeviceStatus)


def test_utc_iso_format():
    assert utc_iso(datetime(2026, 12, 1, 14, 3, 21, 512345, tzinfo=timezone.utc)) == "2026-12-01T14:03:21.512Z"


def test_wait_for_data_returns_when_stopped_and_when_present(tmp_path, monkeypatch):
    """Num clone novo, o edge-sim espera o bootstrap em vez de reiniciar em loop."""
    import threading

    from limiar.edge.simulator import EdgeSettings, wait_for_data
    from limiar.embeddings.weights import load_manifest

    monkeypatch.setenv("LIMIAR_DATA_DIR", str(tmp_path))
    s = EdgeSettings(manifest=tmp_path / "processed" / "manifest.csv", backbone="farl-vit-b16")
    stop = threading.Event()
    stop.set()
    assert wait_for_data(s, stop, every_s=0.01) is False  # nada pronto e pediram para parar
    s.manifest.parent.mkdir(parents=True)
    s.manifest.write_text("x")
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / load_manifest()["farl-vit-b16"].file).write_bytes(b"x")
    assert wait_for_data(s, threading.Event(), every_s=0.01) is True
