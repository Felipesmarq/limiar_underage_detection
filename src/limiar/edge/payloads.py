"""Payloads do contrato MQTT v1 (spec 005, R6 e R9). Funções puras."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

import numpy as np

from limiar.edge.frames import Frame

SCHEMA_VERSION = "1.0"


def utc_iso(dt: datetime | None = None) -> str:
    """RFC 3339 em UTC, com milissegundos, como nos exemplos do contrato."""
    dt = (dt or datetime.now(timezone.utc)).astimezone(timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%S.") + f"{dt.microsecond // 1000:03d}Z"


def embedding_event(
    device_id: str,
    embedding: np.ndarray,
    backbone: str,
    weights_sha256: str,
    face: dict,
    captured_at: datetime,
    detect_ms: float,
    embed_ms: float,
    frame: Frame | None,
    event_id: str | None = None,
) -> dict:
    vec = np.asarray(embedding, dtype=np.float64)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "event_id": event_id or str(uuid.uuid4()),
        "device_id": device_id,
        "captured_at": utc_iso(captured_at),
        "published_at": utc_iso(),
        "backbone": {"name": backbone, "weights_sha256": weights_sha256},
        "embedding_dim": int(vec.shape[0]),
        # 7 casas mudam a norma em ~1e-6, bem dentro da tolerância de 1e-3 do contrato.
        "embedding": [round(float(x), 7) for x in vec],
        "face": face,
        "timing_ms": {"detect": round(float(detect_ms), 3), "embed": round(float(embed_ms), 3)},
    }
    if frame is not None:  # só existe porque o edge é simulado (contrato MQTT)
        payload["evaluation_label"] = {
            "age": int(frame.age), "source_dataset": frame.dataset, "sample_id": frame.sample_id,
        }
    return payload


def device_status(
    device_id: str,
    status: str,
    site_label: str | None = None,
    uptime_s: float | None = None,
    events_published: int | None = None,
    events_dropped: int | None = None,
    target_fps: float | None = None,
    sent_at: datetime | None = None,
) -> dict:
    payload = {"schema_version": SCHEMA_VERSION, "device_id": device_id, "status": status, "sent_at": utc_iso(sent_at)}
    optional = {"site_label": site_label, "uptime_s": None if uptime_s is None else round(float(uptime_s), 1),
                "events_published": events_published, "events_dropped": events_dropped, "target_fps": target_fps}
    payload.update({k: v for k, v in optional.items() if v is not None})
    return payload
