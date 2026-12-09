"""Spec 006, CA4 e CA5: ingestor de ponta a ponta com Mosquitto e Postgres descartáveis."""

import json
import threading
import time
import uuid
from pathlib import Path

import paho.mqtt.client as mqtt
import psycopg
import pytest

from limiar.ingestor.service import Ingestor, Settings

pytestmark = pytest.mark.db
EX = Path(__file__).resolve().parents[2] / "contracts" / "mqtt" / "examples"


def publish(host, port, topic, payload: bytes, retain=False):
    c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"pub-{uuid.uuid4().hex[:6]}", protocol=mqtt.MQTTv5)
    c.connect(host, port)
    c.loop_start()
    c.publish(topic, payload, qos=1, retain=retain).wait_for_publish(5)
    c.disconnect()
    c.loop_stop()


def start(host, port, url, tmp_path):
    ing = Ingestor(Settings(mqtt_host=host, mqtt_port=port, database_url=url,
                            heartbeat_file=tmp_path / "alive", heartbeat_every_s=0.2))
    t = threading.Thread(target=ing.run, daemon=True)
    t.start()
    assert ing.wait_connected(10)
    time.sleep(0.3)  # deixa a assinatura chegar ao broker
    return ing, t


def wait_count(url, sql, expected, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        with psycopg.connect(url) as c:
            n = c.execute(sql).fetchone()[0]
        if n == expected:
            return n
        time.sleep(0.1)
    return n


def event(event_id):
    e = json.loads((EX / "embedding_event.valid.json").read_text())
    e["event_id"] = event_id
    return json.dumps(e).encode()


def test_end_to_end_and_persistent_session(mqtt_broker, clean_db, tmp_path):
    host, port = mqtt_broker
    ing, t = start(host, port, clean_db, tmp_path)
    publish(host, port, "limiar/v1/devices/totem-01/status", (EX / "device_status.online.json").read_bytes(), retain=True)
    publish(host, port, "limiar/v1/devices/totem-01/embeddings", event(str(uuid.uuid4())))
    publish(host, port, "limiar/v1/devices/totem-01/embeddings",
            (EX / "embedding_event.invalid_image_field.json").read_bytes())
    assert wait_count(clean_db, "SELECT count(*) FROM raw.embedding_event", 1) == 1        # CA4
    assert wait_count(clean_db, "SELECT count(*) FROM raw.device_status", 1) == 1
    assert wait_count(clean_db, "SELECT count(*) FROM raw.rejected_message WHERE reason = 'schema'", 1) == 1
    assert (tmp_path / "alive").exists()  # batimento do healthcheck
    ing.stop()
    t.join(10)

    # CA5: publicado com o ingestor fora; chega quando ele volta (mesmo client_id, sessão persistente).
    offline_id = str(uuid.uuid4())
    publish(host, port, "limiar/v1/devices/totem-01/embeddings", event(offline_id))
    ing2, t2 = start(host, port, clean_db, tmp_path)
    try:
        assert wait_count(clean_db, f"SELECT count(*) FROM raw.embedding_event WHERE event_id = '{offline_id}'", 1) == 1
        # O status retained é reentregue na reconexão, mas não duplica.
        assert wait_count(clean_db, "SELECT count(*) FROM raw.device_status", 1, timeout=1.5) == 1
    finally:
        ing2.stop()
        t2.join(10)


def test_db_failure_exits_without_ack_and_message_is_redelivered(mqtt_broker, clean_db, tmp_path):
    """R3 (crash-only): banco cai → sem ack, saída com código 3 → reentrega ao voltar."""
    host, port = mqtt_broker
    ing, t = start(host, port, clean_db, tmp_path)
    with psycopg.connect(clean_db, autocommit=True) as admin:  # derruba a conexão do ingestor
        admin.execute("SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                      "WHERE datname = 'limiar' AND pid <> pg_backend_pid()")
    lost_id = str(uuid.uuid4())
    publish(host, port, "limiar/v1/devices/totem-01/embeddings", event(lost_id))
    t.join(10)
    assert not t.is_alive() and ing.failed is not None
    assert wait_count(clean_db, f"SELECT count(*) FROM raw.embedding_event WHERE event_id = '{lost_id}'", 0, 0.5) == 0

    ing2, t2 = start(host, port, clean_db, tmp_path)  # "o compose reinicia"
    try:
        assert wait_count(clean_db, f"SELECT count(*) FROM raw.embedding_event WHERE event_id = '{lost_id}'", 1) == 1
    finally:
        ing2.stop()
        t2.join(10)
