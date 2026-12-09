"""Spec 006, CA3: gravação em raw.* (Postgres descartável)."""

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import psycopg
import pytest

from limiar.ingestor.store import Store
from limiar.ingestor.validation import validate

pytestmark = pytest.mark.db
EX = Path(__file__).resolve().parents[2] / "contracts" / "mqtt" / "examples"


def msg(name, topic_kind):
    return validate(f"limiar/v1/devices/totem-01/{topic_kind}", (EX / name).read_bytes())


def q(url, sql):
    with psycopg.connect(url) as c:
        return c.execute(sql).fetchall()


def test_event_idempotent_and_device_created_first(clean_db):
    with psycopg.connect(clean_db, autocommit=True) as conn:
        s = Store(conn)
        ev = msg("embedding_event.valid.json", "embeddings")
        assert s.save(ev) == "aceito"
        assert s.save(ev) == "duplicado"
        assert s.counts["evento_aceito"] == 1 and s.counts["evento_duplicado"] == 1
    assert q(clean_db, "SELECT device_id, last_status FROM raw.device") == [("totem-01", None)]
    row = q(clean_db, "SELECT embedding_dim, cardinality(embedding), label_age, label_source, face_detector FROM raw.embedding_event")
    assert row == [(512, 512, 15, "utkface", "precropped")]


def test_status_retained_dedupe_and_lwt(clean_db):
    online = msg("device_status.online.json", "status")
    offline = msg("device_status.lwt_offline.json", "status")  # mesmo sent_at do online (horário da conexão)
    t0 = datetime(2026, 12, 1, 14, 10, tzinfo=timezone.utc)
    with psycopg.connect(clean_db, autocommit=True) as conn:
        s = Store(conn)
        assert s.save(online, t0) == "aceito"
        assert s.save(online, t0 + timedelta(minutes=5)) == "duplicado"  # retained reentregue
        assert q(clean_db, "SELECT last_status, last_status_at, site_label FROM raw.device") == [
            ("online", t0, "Totem simulado 01")]
        assert s.save(offline, t0 + timedelta(minutes=9)) == "aceito"
    assert q(clean_db, "SELECT last_status, last_status_at FROM raw.device") == [("offline", t0 + timedelta(minutes=9))]
    assert q(clean_db, "SELECT count(*) FROM raw.device_status") == [(2,)]


def test_rejection_row(clean_db):
    r = validate("limiar/v1/devices/totem-01/embeddings", (EX / "embedding_event.invalid_image_field.json").read_bytes())
    with psycopg.connect(clean_db, autocommit=True) as conn:
        assert Store(conn).save(r) == "rejeitado"
    (topic, reason, nbytes, head), = q(clean_db, "SELECT topic, reason, payload_bytes, payload_head FROM raw.rejected_message")
    assert reason == "schema" and nbytes > 0 and head.startswith("{")
