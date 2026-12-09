"""Spec 006, CA1 e CA2: validação contra o contrato MQTT v1."""

import json
import math
from pathlib import Path

import pytest

from limiar.ingestor.validation import DeviceStatus, EmbeddingEvent, Rejection, validate

EX = Path(__file__).resolve().parents[2] / "contracts" / "mqtt" / "examples"
T_EMB = "limiar/v1/devices/totem-01/embeddings"
T_ST = "limiar/v1/devices/totem-01/status"


def valid_event() -> dict:
    return json.loads((EX / "embedding_event.valid.json").read_text())


def b(obj) -> bytes:
    return json.dumps(obj).encode()


def test_contract_examples():
    assert isinstance(validate(T_EMB, (EX / "embedding_event.valid.json").read_bytes()), EmbeddingEvent)
    r = validate(T_EMB, (EX / "embedding_event.invalid_image_field.json").read_bytes())
    assert isinstance(r, Rejection) and r.reason == "schema" and "image_b64" in r.detail
    for f in ("device_status.online.json", "device_status.lwt_offline.json"):
        assert isinstance(validate(T_ST, (EX / f).read_bytes()), DeviceStatus)


def _reason(topic, raw):
    r = validate(topic, raw)
    assert isinstance(r, Rejection), r
    return r.reason


def test_json_errors():
    assert _reason(T_EMB, b"{nao e json") == "json"
    assert _reason(T_EMB, b"\xff\xfe") == "json"
    nan_payload = (EX / "embedding_event.valid.json").read_text().replace("0.013858", "NaN", 1).encode()
    assert _reason(T_EMB, nan_payload) == "schema"  # o contrato MQTT manda registrar NaN como "schema"
    assert _reason(T_EMB, nan_payload.replace(b"NaN", b"-Infinity", 1)) == "schema"
    assert _reason(T_EMB, b"[1, 2]") == "schema"


@pytest.mark.parametrize(
    "mutate",
    [
        lambda e: e.update(captured_at="2026-13-45T99:00:00Z"),  # date-time inválido (precisa do rfc3339-validator)
        lambda e: e.update(event_id="nao-e-uuid"),
        lambda e: e.update(device_id="TOTEM_01"),
        lambda e: e["backbone"].update(name="resnet"),
        lambda e: e["face"].update(score=1.5),
        lambda e: e.pop("embedding_dim"),
        lambda e: e.update(image_b64="iVBOR"),  # Art. 2: nenhum campo de imagem
    ],
)
def test_schema_errors(mutate):
    e = valid_event()
    mutate(e)
    topic = T_EMB if e.get("device_id", "totem-01") == "totem-01" else "limiar/v1/devices/TOTEM_01/embeddings"
    assert _reason(topic, b(e)) == "schema"


def test_topic_and_device_mismatch():
    assert _reason("limiar/v2/devices/totem-01/embeddings", b(valid_event())) == "topico"
    assert _reason("limiar/v1/devices/totem-01/fotos", b(valid_event())) == "topico"
    assert _reason("limiar/v1/devices/totem-02/embeddings", b(valid_event())) == "device_id_mismatch"


def test_embedding_rules():
    e = valid_event()
    e["embedding_dim"] = 511
    assert _reason(T_EMB, b(e)) == "embedding_len"
    e = valid_event()
    e["embedding"] = [x * 2 for x in e["embedding"]]
    assert _reason(T_EMB, b(e)) == "not_normalized"
    e = valid_event()
    s = math.sqrt(sum(x * x for x in e["embedding"]))
    e["embedding"] = [x / s * (1 + 5e-4) for x in e["embedding"]]  # dentro da tolerância 1e-3
    assert isinstance(validate(T_EMB, b(e)), EmbeddingEvent)


def test_rejection_payload_head_is_bounded_and_text_safe():
    r = validate(T_EMB, b"\x00" * 5000)
    assert r.payload_bytes == 5000 and len(r.payload_head) == 2048 and "\x00" not in r.payload_head
