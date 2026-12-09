"""Serviço do ingestor (spec 006, R1–R3, R13–R15).

paho-mqtt 2.x, MQTT 5, sessão persistente (client_id fixo, clean_start=False) e ack manual
depois do commit. Se o banco falhar, o loop para e o processo sai com código ≠ 0: o compose
reinicia e o broker reentrega o que ficou sem ack (crash-only).
"""

from __future__ import annotations

import logging
import os
import signal
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import paho.mqtt.client as mqtt
import psycopg
from paho.mqtt.packettypes import PacketTypes
from paho.mqtt.properties import Properties

from limiar.ingestor.store import Store
from limiar.ingestor.validation import validate
from limiar.settings import database_url

log = logging.getLogger("limiar.ingestor")

TOPICS = ("limiar/v1/devices/+/embeddings", "limiar/v1/devices/+/status")
CLIENT_ID = "limiar-ingestor"
SESSION_EXPIRY_S = 3600
HEARTBEAT_FILE = Path(os.environ.get("LIMIAR_INGESTOR_HEARTBEAT", "/tmp/ingestor.alive"))
EXIT_DB_FAILURE = 3


@dataclass
class Settings:
    mqtt_host: str = field(default_factory=lambda: os.environ.get("LIMIAR_MQTT_HOST", "mosquitto"))
    mqtt_port: int = field(default_factory=lambda: int(os.environ.get("LIMIAR_MQTT_PORT", "1883")))
    database_url: str = field(default_factory=database_url)
    client_id: str = CLIENT_ID
    heartbeat_file: Path = HEARTBEAT_FILE
    heartbeat_every_s: float = 10.0
    log_every_s: float = 60.0


class Ingestor:
    def __init__(self, settings: Settings | None = None):
        self.s = settings or Settings()
        self.conn = psycopg.connect(self.s.database_url, autocommit=True)
        self.store = Store(self.conn)
        self.failed: BaseException | None = None
        self._stop = threading.Event()
        self._connected = threading.Event()
        self.client = mqtt.Client(
            mqtt.CallbackAPIVersion.VERSION2,
            client_id=self.s.client_id,
            protocol=mqtt.MQTTv5,
            manual_ack=True,
        )
        self.client.on_connect = self._on_connect
        self.client.on_disconnect = self._on_disconnect
        self.client.on_message = self._on_message

    # --- callbacks do paho ------------------------------------------------------------
    def _on_connect(self, client, userdata, flags, reason_code, properties):
        if reason_code.is_failure:
            log.error("conexão recusada pelo broker: %s", reason_code)
            return
        log.info("conectado a %s:%s (sessão existente: %s)", self.s.mqtt_host, self.s.mqtt_port,
                 getattr(flags, "session_present", "?"))
        client.subscribe([(t, 1) for t in TOPICS])
        self._connected.set()

    def _on_disconnect(self, client, userdata, flags, reason_code, properties):
        self._connected.clear()
        if not self._stop.is_set():
            log.warning("desconectado do broker (%s); o paho tenta reconectar", reason_code)

    def _on_message(self, client, userdata, message: mqtt.MQTTMessage):
        if self.failed is not None:
            return  # não grava nem dá ack depois de uma falha de banco
        try:
            self.store.save(validate(message.topic, message.payload))
        except psycopg.Error as e:
            log.error("falha no banco; sem ack, saindo para o broker reentregar: %s", e)
            self.failed = e
            self._stop.set()
            return
        client.ack(message.mid, message.qos)

    # --- laço principal ---------------------------------------------------------------
    def run(self) -> int:
        props = Properties(PacketTypes.CONNECT)
        props.SessionExpiryInterval = SESSION_EXPIRY_S
        self.client.reconnect_delay_set(min_delay=1, max_delay=10)
        self.client.connect(self.s.mqtt_host, self.s.mqtt_port, keepalive=30, clean_start=False, properties=props)
        self.client.loop_start()
        last_log = time.monotonic()
        try:
            while not self._stop.is_set():
                if self._connected.is_set() and self._db_alive():
                    self.s.heartbeat_file.touch()
                if time.monotonic() - last_log >= self.s.log_every_s:
                    self._log_counts()
                    last_log = time.monotonic()
                # Enquanto não conecta, checa a cada 0,2 s, para o primeiro batimento sair logo.
                self._stop.wait(self.s.heartbeat_every_s if self._connected.is_set() else 0.2)
        finally:
            self.client.disconnect()
            self.client.loop_stop()
            self._log_counts()
            self.conn.close()
        return EXIT_DB_FAILURE if self.failed is not None else 0

    def stop(self) -> None:
        self._stop.set()

    def wait_connected(self, timeout: float = 10.0) -> bool:
        return self._connected.wait(timeout)

    def _db_alive(self) -> bool:
        try:
            self.conn.execute("SELECT 1")
            return True
        except psycopg.Error as e:
            log.error("banco indisponível: %s", e)
            self.failed = e
            self._stop.set()
            return False

    def _log_counts(self) -> None:
        c: Counter = self.store.counts
        rej = {k.removeprefix("rejeitado_"): v for k, v in c.items() if k.startswith("rejeitado_")}
        log.info("eventos %d aceitos, %d duplicados | status %d aceitos, %d duplicados | rejeitados %s",
                 c["evento_aceito"], c["evento_duplicado"], c["status_aceito"], c["status_duplicado"], rej or 0)


def main() -> int:
    logging.basicConfig(level=os.environ.get("LIMIAR_LOG_LEVEL", "INFO"),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ing = Ingestor()
    signal.signal(signal.SIGTERM, lambda *_: ing.stop())
    signal.signal(signal.SIGINT, lambda *_: ing.stop())
    return ing.run()
