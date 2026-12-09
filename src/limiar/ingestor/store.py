"""Gravação em raw.* (spec 006, R8–R12; contracts/db/01_schema.sql).

Cada mensagem é gravada numa transação. As funções devolvem o que aconteceu ("aceito",
"duplicado" ou "rejeitado") para os contadores do serviço.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone

import psycopg

from limiar.ingestor.validation import DeviceStatus, EmbeddingEvent, Rejection, parse_timestamp

_UPSERT_DEVICE = """
INSERT INTO raw.device (device_id) VALUES (%s)
ON CONFLICT (device_id) DO NOTHING
"""

_INSERT_EVENT = """
INSERT INTO raw.embedding_event (
    event_id, device_id, schema_version, captured_at, published_at, received_at,
    backbone, backbone_weights_sha256, embedding_dim, embedding,
    face_detector, face_score, face_bbox_norm, detect_ms, embed_ms,
    label_age, label_source, label_sample_id)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s::real[], %s, %s, %s::real[], %s, %s, %s, %s, %s)
ON CONFLICT (event_id) DO NOTHING
RETURNING event_id
"""

_INSERT_STATUS = """
INSERT INTO raw.device_status (
    device_id, status, sent_at, received_at, uptime_s, events_published, events_dropped, target_fps)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
ON CONFLICT (device_id, sent_at, status) DO NOTHING
RETURNING status_id
"""

# Só um status novo atualiza o device; last_status_at = received_at (o sent_at da Last Will
# é o horário da conexão, não o da queda).
_UPDATE_DEVICE_STATUS = """
UPDATE raw.device
SET last_status = %s, last_status_at = %s, site_label = COALESCE(%s, site_label)
WHERE device_id = %s
"""

_INSERT_REJECTION = """
INSERT INTO raw.rejected_message (topic, received_at, reason, detail, payload_bytes, payload_head)
VALUES (%s, %s, %s, %s, %s, %s)
"""


def _now() -> datetime:
    return datetime.now(timezone.utc)


class Store:
    def __init__(self, conn: psycopg.Connection):
        self.conn = conn
        self.counts: Counter = Counter()

    def save_event(self, msg: EmbeddingEvent, received_at: datetime | None = None) -> str:
        p = msg.payload
        face, timing, label = p["face"], p.get("timing_ms") or {}, p.get("evaluation_label")
        with self.conn.transaction(), self.conn.cursor() as cur:
            cur.execute(_UPSERT_DEVICE, (msg.device_id,))
            cur.execute(
                _INSERT_EVENT,
                (
                    p["event_id"], msg.device_id, p["schema_version"],
                    parse_timestamp(p["captured_at"]), parse_timestamp(p["published_at"]), received_at or _now(),
                    p["backbone"]["name"], p["backbone"]["weights_sha256"], p["embedding_dim"], p["embedding"],
                    face["detector"], face["score"], face["bbox_norm"], timing.get("detect"), timing.get("embed"),
                    label["age"] if label else None, label["source_dataset"] if label else None,
                    label["sample_id"] if label else None,
                ),
            )
            inserted = cur.fetchone() is not None
        outcome = "aceito" if inserted else "duplicado"
        self.counts[f"evento_{outcome}"] += 1
        return outcome

    def save_status(self, msg: DeviceStatus, received_at: datetime | None = None) -> str:
        p, received = msg.payload, received_at or _now()
        with self.conn.transaction(), self.conn.cursor() as cur:
            cur.execute(_UPSERT_DEVICE, (msg.device_id,))
            cur.execute(
                _INSERT_STATUS,
                (msg.device_id, p["status"], parse_timestamp(p["sent_at"]), received, p.get("uptime_s"),
                 p.get("events_published"), p.get("events_dropped"), p.get("target_fps")),
            )
            inserted = cur.fetchone() is not None
            if inserted:
                cur.execute(_UPDATE_DEVICE_STATUS, (p["status"], received, p.get("site_label"), msg.device_id))
        outcome = "aceito" if inserted else "duplicado"
        self.counts[f"status_{outcome}"] += 1
        return outcome

    def save_rejection(self, rej: Rejection, received_at: datetime | None = None) -> str:
        with self.conn.transaction(), self.conn.cursor() as cur:
            cur.execute(
                _INSERT_REJECTION,
                (rej.topic, received_at or _now(), rej.reason, rej.detail, rej.payload_bytes, rej.payload_head),
            )
        self.counts[f"rejeitado_{rej.reason}"] += 1
        return "rejeitado"

    def save(self, msg, received_at: datetime | None = None) -> str:
        if isinstance(msg, Rejection):
            return self.save_rejection(msg, received_at)
        if isinstance(msg, EmbeddingEvent):
            return self.save_event(msg, received_at)
        return self.save_status(msg, received_at)
