"""Um totem simulado: um cliente MQTT com a sua Last Will (spec 005, R2, R9–R11)."""

from __future__ import annotations

import json
import logging
import threading
import time

import paho.mqtt.client as mqtt

from limiar.edge.payloads import device_status

log = logging.getLogger("limiar.edge")


def topic(device_id: str, kind: str) -> str:
    return f"limiar/v1/devices/{device_id}/{kind}"


class Totem:
    def __init__(self, index: int, host: str, port: int, target_fps: float):
        self.device_id = f"totem-{index:02d}"
        self.site_label = f"Totem simulado {index:02d}"
        self.host, self.port, self.target_fps = host, port, target_fps
        self.events_published = 0
        self.events_dropped = 0
        self.started = time.monotonic()
        self.connected = threading.Event()
        self.client = mqtt.Client(
            mqtt.CallbackAPIVersion.VERSION2, client_id=f"limiar-edge-{self.device_id}", protocol=mqtt.MQTTv5
        )
        # Last Will (R10): montada na conexão, então o sent_at é o horário da conexão (contrato MQTT).
        will = device_status(self.device_id, "offline")
        self.client.will_set(topic(self.device_id, "status"), json.dumps(will), qos=1, retain=True)
        self.client.on_connect = self._on_connect
        self.client.on_disconnect = lambda *a: self.connected.clear()

    def _on_connect(self, client, userdata, flags, reason_code, properties):
        if reason_code.is_failure:
            log.error("%s: conexão recusada (%s)", self.device_id, reason_code)
            return
        self.connected.set()
        self.publish_status("online")  # R9: online ao (re)conectar

    def connect(self) -> None:
        self.client.reconnect_delay_set(min_delay=1, max_delay=10)
        self.client.connect(self.host, self.port, keepalive=30)
        self.client.loop_start()

    def status_payload(self, status: str) -> dict:
        return device_status(
            self.device_id, status, site_label=self.site_label,
            uptime_s=time.monotonic() - self.started, events_published=self.events_published,
            events_dropped=self.events_dropped, target_fps=self.target_fps,
        )

    def publish_status(self, status: str) -> mqtt.MQTTMessageInfo:
        return self.client.publish(topic(self.device_id, "status"), json.dumps(self.status_payload(status)),
                                   qos=1, retain=True)

    def publish_event(self, payload_bytes: bytes) -> None:
        info = self.client.publish(topic(self.device_id, "embeddings"), payload_bytes, qos=1, retain=False)
        if info.rc == mqtt.MQTT_ERR_SUCCESS:
            self.events_published += 1
        else:
            self.events_dropped += 1
            log.warning("%s: publicação falhou (%s)", self.device_id, mqtt.error_string(info.rc))

    def shutdown(self) -> None:
        """R11: offline retained antes de desconectar (a Last Will só dispara em queda abrupta)."""
        try:
            if self.connected.is_set():
                self.publish_status("offline").wait_for_publish(3)
        finally:
            self.client.disconnect()
            self.client.loop_stop()
