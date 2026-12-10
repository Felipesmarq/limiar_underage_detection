"""Spec 005, CA3–CA5: edge simulado com Mosquitto (e ingestor/Postgres) descartáveis."""

import json
import os
import signal
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime
from statistics import median

import paho.mqtt.client as mqtt
import psycopg
import pytest

from edge_fixtures import make_stream_volume
from limiar.edge.fake import FakeEncoder
from limiar.edge.simulator import EdgeSettings, Simulator
from limiar.ingestor.service import Ingestor, Settings
from limiar.ingestor.validation import DeviceStatus, EmbeddingEvent, validate

pytestmark = pytest.mark.db


class Listener:
    """Assina tudo dos totens e guarda (tópico, payload, retained)."""

    def __init__(self, host, port):
        self.msgs, self.lock = [], threading.Lock()
        self.c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"ouvinte-{uuid.uuid4().hex[:6]}",
                             protocol=mqtt.MQTTv5)
        self.c.on_message = lambda c, u, m: self._add(m)
        self.c.connect(host, port)
        self.c.subscribe("limiar/v1/devices/#", qos=1)
        self.c.loop_start()
        time.sleep(0.3)

    def _add(self, m):
        with self.lock:
            self.msgs.append((m.topic, json.loads(m.payload), m.retain))

    def statuses(self, status):
        with self.lock:
            return [(t, p) for t, p, _ in self.msgs if t.endswith("/status") and p["status"] == status]

    def wait(self, pred, timeout=10):
        deadline = time.time() + timeout
        while time.time() < deadline:
            if pred():
                return True
            time.sleep(0.1)
        return False

    def close(self):
        self.c.disconnect()
        self.c.loop_stop()


@pytest.fixture()
def volume(tmp_path, monkeypatch):
    monkeypatch.setenv("LIMIAR_DATA_DIR", str(tmp_path))
    return make_stream_volume(tmp_path)


def settings(host, port, volume, tmp_path, **kw):
    base = dict(mqtt_host=host, mqtt_port=port, totems=2, fps=4.0, backbone="farl-vit-b16", detector="precropped",
                threads=1, heartbeat_s=1.0, max_events=12, api_url=None, manifest=volume,
                alive_file=tmp_path / "edge.alive")
    base.update(kw)
    return EdgeSettings(**base)


def test_two_totems_publish_valid_events_rate_and_status(mqtt_broker, volume, tmp_path):
    host, port = mqtt_broker
    ear = Listener(host, port)
    sim = Simulator(settings(host, port, volume, tmp_path), FakeEncoder())
    assert sim.run() == 0
    assert ear.wait(lambda: len(ear.statuses("offline")) == 2)
    events = [(t, p) for t, p, _ in ear.msgs if t.endswith("/embeddings")]
    assert len(events) == 12 and {p["device_id"] for _, p in events} == {"totem-01", "totem-02"}
    for t, p in events:  # CA3: tudo dentro do contrato
        assert isinstance(validate(t, json.dumps(p).encode()), EmbeddingEvent)
        assert p["evaluation_label"]["source_dataset"] == "utkface"
    for st in ("online", "offline"):
        for t, p in ear.statuses(st):
            assert isinstance(validate(t, json.dumps(p).encode()), DeviceStatus)
    assert len(ear.statuses("online")) >= 2 and (tmp_path / "edge.alive").exists()
    for dev in ("totem-01", "totem-02"):  # ritmo: 4 quadros/s → 0,25 s (±20%)
        ts = sorted(datetime.fromisoformat(p["captured_at"].replace("Z", "+00:00")) for _, p in events
                    if p["device_id"] == dev)
        gaps = [(b - a).total_seconds() for a, b in zip(ts, ts[1:])]
        assert 0.2 <= median(gaps) <= 0.3, gaps
    ear.close()


def _spawn(host, port, data_dir):
    env = {**os.environ, "LIMIAR_EDGE_FAKE_ENCODER": "1", "LIMIAR_DATA_DIR": str(data_dir),
           "LIMIAR_MQTT_HOST": host, "LIMIAR_MQTT_PORT": str(port), "LIMIAR_EDGE_TOTEMS": "2",
           "LIMIAR_EDGE_FPS": "2", "LIMIAR_EDGE_HEARTBEAT_FILE": str(data_dir / "alive")}
    return subprocess.Popen([sys.executable, "-m", "limiar.edge"], env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGKILL])
def test_offline_on_sigterm_and_last_will_on_sigkill(mqtt_broker, volume, tmp_path, sig):
    """CA4: SIGTERM → o totem publica offline; SIGKILL → o broker publica a Last Will."""
    host, port = mqtt_broker
    ear = Listener(host, port)
    proc = _spawn(host, port, tmp_path)
    try:
        assert ear.wait(lambda: len({t for t, _ in ear.statuses("online")}) == 2, 20)
        before = len(ear.statuses("offline"))
        proc.send_signal(sig)
        assert proc.wait(15) in (0, -signal.SIGKILL)
        assert ear.wait(lambda: len(ear.statuses("offline")) - before == 2)
        offs = ear.statuses("offline")[before:]
        assert {p["device_id"] for _, p in offs} == {"totem-01", "totem-02"}
        if sig == signal.SIGTERM:  # publicado pelo próprio totem: traz os contadores
            assert all("events_published" in p for _, p in offs)
        else:  # Last Will: payload mínimo montado na conexão
            assert all("events_published" not in p for _, p in offs)
    finally:
        if proc.poll() is None:
            proc.kill()
        ear.close()


def test_end_to_end_with_ingestor(mqtt_broker, clean_db, volume, tmp_path):
    """CA5: edge → Mosquitto → ingestor → raw.embedding_event, com a idade real."""
    host, port = mqtt_broker
    ing = Ingestor(Settings(mqtt_host=host, mqtt_port=port, database_url=clean_db,
                            heartbeat_file=tmp_path / "ing.alive", heartbeat_every_s=0.2))
    t = threading.Thread(target=ing.run, daemon=True)
    t.start()
    assert ing.wait_connected(10)
    time.sleep(0.3)
    sim = Simulator(settings(host, port, volume, tmp_path, max_events=8), FakeEncoder())
    sim.run()
    deadline = time.time() + 15  # espera os 8 eventos e o offline dos dois totens (sob carga, chegam depois)
    while time.time() < deadline:
        with psycopg.connect(clean_db) as c:
            n = c.execute("SELECT count(*) FROM raw.embedding_event WHERE label_age IS NOT NULL").fetchone()[0]
            offline = c.execute("SELECT count(*) FROM raw.device WHERE last_status = 'offline'").fetchone()[0]
        if n == 8 and offline == 2:
            break
        time.sleep(0.2)
    ing.stop()
    t.join(10)
    assert n == 8
    with psycopg.connect(clean_db) as c:
        devices = c.execute("SELECT device_id, last_status FROM raw.device ORDER BY 1").fetchall()
        rejected = c.execute("SELECT count(*) FROM raw.rejected_message").fetchone()[0]
    assert devices == [("totem-01", "offline"), ("totem-02", "offline")] and rejected == 0
