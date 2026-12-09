"""Validação das mensagens MQTT contra o contrato v1 (spec 006, R4–R7; contracts/mqtt/README.md).

Funções puras: recebem o tópico e os bytes do payload e devolvem a mensagem validada ou
uma rejeição com o motivo. Não dependem de MQTT nem de banco.
"""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass, field
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from limiar.settings import REPO_ROOT

TOPIC_RE = re.compile(r"^limiar/v1/devices/(?P<device_id>[^/]+)/(?P<kind>embeddings|status)$")
NORM_TOLERANCE = 1e-3
PAYLOAD_HEAD_BYTES = 2048

REASONS = ("json", "schema", "topico", "device_id_mismatch", "embedding_len", "not_normalized")


def contracts_dir() -> Path:
    return Path(os.environ.get("LIMIAR_CONTRACTS_DIR", REPO_ROOT / "contracts" / "mqtt"))


@lru_cache(maxsize=None)
def _validator(name: str) -> Draft202012Validator:
    schema = json.loads((contracts_dir() / f"{name}.schema.json").read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    # Sem format_checker, "uuid" e "date-time" passariam sem checagem (armadilha do contrato).
    return Draft202012Validator(schema, format_checker=Draft202012Validator.FORMAT_CHECKER)


def _assert_formats_are_checked() -> None:
    """Falha cedo se o rfc3339-validator não estiver instalado (date-time viraria no-op)."""
    if "date-time" not in Draft202012Validator.FORMAT_CHECKER.checkers:
        raise RuntimeError("instale rfc3339-validator: sem ele o jsonschema não valida date-time")


@dataclass(frozen=True)
class Rejection:
    topic: str
    reason: str
    detail: str
    payload_bytes: int
    payload_head: str


@dataclass(frozen=True)
class EmbeddingEvent:
    device_id: str
    payload: dict[str, Any]

    @property
    def event_id(self) -> str:
        return self.payload["event_id"]


@dataclass(frozen=True)
class DeviceStatus:
    device_id: str
    payload: dict[str, Any] = field(default_factory=dict)


Message = EmbeddingEvent | DeviceStatus


def _reject(topic: str, raw: bytes, reason: str, detail: str) -> Rejection:
    # O TEXT do Postgres não aceita NUL: troca por U+FFFD, como os bytes inválidos.
    head = raw[:PAYLOAD_HEAD_BYTES].decode("utf-8", errors="replace").replace("\x00", "\ufffd")
    return Rejection(topic.replace("\x00", "\ufffd"), reason, detail[:2000].replace("\x00", "\ufffd"), len(raw), head)


class NonFiniteNumber(ValueError):
    pass


def _no_constants(name: str):
    raise NonFiniteNumber(f"número não finito no payload: {name}")


def parse_timestamp(text: str) -> datetime:
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def validate(topic: str, raw: bytes) -> Message | Rejection:
    """Aplica as regras do contrato na ordem: parse → schema → tópico → embedding."""
    _assert_formats_are_checked()
    m = TOPIC_RE.match(topic)
    if not m:
        return _reject(topic, raw, "topico", "tópico fora de limiar/v1/devices/{device_id}/{embeddings|status}")
    kind = m["kind"]

    try:
        payload = json.loads(raw.decode("utf-8"), parse_constant=_no_constants)
    except NonFiniteNumber as e:  # o contrato manda registrar NaN/Infinity como "schema"
        return _reject(topic, raw, "schema", str(e))
    except (UnicodeDecodeError, ValueError) as e:  # JSONDecodeError é ValueError
        return _reject(topic, raw, "json", str(e))
    if not isinstance(payload, dict):
        return _reject(topic, raw, "schema", "o payload precisa ser um objeto JSON")

    validator = _validator("embedding_event" if kind == "embeddings" else "device_status")
    error = next(iter(sorted(validator.iter_errors(payload), key=lambda e: list(e.path))), None)
    if error is not None:
        where = "/".join(map(str, error.path)) or "(raiz)"
        return _reject(topic, raw, "schema", f"{where}: {error.message}")

    if payload["device_id"] != m["device_id"]:
        return _reject(topic, raw, "device_id_mismatch",
                       f"tópico {m['device_id']!r} × payload {payload['device_id']!r}")

    if kind == "status":
        return DeviceStatus(payload["device_id"], payload)

    emb = payload["embedding"]
    if len(emb) != payload["embedding_dim"]:
        return _reject(topic, raw, "embedding_len", f"len(embedding)={len(emb)} ≠ embedding_dim={payload['embedding_dim']}")
    norm = math.sqrt(math.fsum(x * x for x in emb))
    if not abs(norm - 1.0) < NORM_TOLERANCE:
        return _reject(topic, raw, "not_normalized", f"‖embedding‖₂ = {norm:.6f}")
    return EmbeddingEvent(payload["device_id"], payload)
