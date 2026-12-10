"""Laço do edge simulado (spec 005): agenda os totens, codifica e publica.

Um encoder compartilhado e um cliente MQTT por totem, num processo só (contrato MQTT).
"""

from __future__ import annotations

import json
import logging
import os
import signal
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from itertools import cycle
from pathlib import Path

from limiar.edge.frames import FacePreparer, Frame, load_stream, shard
from limiar.edge.payloads import embedding_event
from limiar.edge.totem import Totem, topic
from limiar.ingestor.validation import EmbeddingEvent, validate
from limiar.settings import data_dir

log = logging.getLogger("limiar.edge")


class SelfCheckError(RuntimeError):
    """Um payload montado pelo simulador não passou no contrato (R7): é um bug, não um dado."""


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass
class EdgeSettings:
    mqtt_host: str = field(default_factory=lambda: _env("LIMIAR_MQTT_HOST", "mosquitto"))
    mqtt_port: int = field(default_factory=lambda: int(_env("LIMIAR_MQTT_PORT", "1883")))
    totems: int = field(default_factory=lambda: int(_env("LIMIAR_EDGE_TOTEMS", "3")))
    fps: float = field(default_factory=lambda: float(_env("LIMIAR_EDGE_FPS", "0.5")))
    backbone: str = field(default_factory=lambda: _env("LIMIAR_EDGE_BACKBONE", "farl-vit-b16"))
    detector: str = field(default_factory=lambda: _env("LIMIAR_EDGE_DETECTOR", "precropped"))
    threads: int = field(default_factory=lambda: int(_env("LIMIAR_EDGE_THREADS", "2")))
    heartbeat_s: float = field(default_factory=lambda: float(_env("LIMIAR_EDGE_HEARTBEAT_S", "30")))
    max_events: int = field(default_factory=lambda: int(_env("LIMIAR_EDGE_MAX_EVENTS", "0")))
    api_url: str | None = field(default_factory=lambda: os.environ.get("LIMIAR_API_URL"))
    manifest: Path = field(default_factory=lambda: data_dir() / "processed" / "manifest.csv")
    alive_file: Path = field(default_factory=lambda: Path(_env("LIMIAR_EDGE_HEARTBEAT_FILE", "/tmp/edge.alive")))


def check_champion(api_url: str, backbone: str, weights_sha256: str) -> None:
    """R5 / ADR 0009: avisa se o backbone ou os pesos divergem do champion da API."""
    try:
        with urllib.request.urlopen(f"{api_url.rstrip('/')}/v1/model", timeout=3) as r:  # noqa: S310
            model = json.load(r)
    except Exception as e:  # a API (spec 008) pode não existir ainda
        log.warning("não consegui consultar o champion em %s (%s); seguindo com %s", api_url, e, backbone)
        return
    if model.get("backbone") != backbone or model.get("weights_sha256") != weights_sha256:
        log.warning("o champion usa %s/%s…, mas o edge está com %s/%s…; a batch_inference vai ignorar estes eventos",
                    model.get("backbone"), str(model.get("weights_sha256"))[:12], backbone, weights_sha256[:12])


class Simulator:
    def __init__(self, settings: EdgeSettings, encoder, frames: list[Frame] | None = None, preparer=None):
        self.s = settings
        self.encoder = encoder
        frames = frames if frames is not None else load_stream(settings.manifest)
        self.shards = shard(frames, settings.totems)
        self.preparer = preparer or FacePreparer(settings.detector)
        self.totems = [Totem(i + 1, settings.mqtt_host, settings.mqtt_port, settings.fps) for i in range(settings.totems)]
        self._stop = threading.Event()
        self.published = 0

    def stop(self) -> None:
        self._stop.set()

    def _publish_one(self, totem: Totem, frame: Frame) -> bool:
        captured = datetime.now(timezone.utc)
        prepared = self.preparer(frame)
        if prepared is None:  # sem rosto ou imagem ilegível: quadro descartado
            return False
        t0 = time.perf_counter()
        emb = self.encoder.encode([prepared.image])[0]
        embed_ms = (time.perf_counter() - t0) * 1000
        payload = embedding_event(totem.device_id, emb, self.encoder.name, self.encoder.weights_sha256,
                                  prepared.face, captured, prepared.detect_ms, embed_ms, frame)
        raw = json.dumps(payload, separators=(",", ":")).encode()
        checked = validate(topic(totem.device_id, "embeddings"), raw)  # R7: mesmo validador do ingestor
        if not isinstance(checked, EmbeddingEvent):
            raise SelfCheckError(f"payload fora do contrato ({checked.reason}): {checked.detail}")
        totem.publish_event(raw)
        return True

    def run(self) -> int:
        for t in self.totems:
            t.connect()
        if not all(t.connected.wait(15) for t in self.totems):
            log.error("nem todos os totens conectaram ao broker %s:%s", self.s.mqtt_host, self.s.mqtt_port)
        period = 1.0 / self.s.fps
        start = time.monotonic()
        # Horários escalonados, para os totens não codificarem todos ao mesmo tempo.
        due = [start + i * period / len(self.totems) for i in range(len(self.totems))]
        next_hb = [start + self.s.heartbeat_s] * len(self.totems)
        feeds = [cycle(s) for s in self.shards]
        last_alive = 0.0
        log.info("%d totens, %.2f quadro/s cada, backbone %s, rosto %s",
                 len(self.totems), self.s.fps, self.encoder.name, self.s.detector)
        try:
            while not self._stop.is_set():
                now = time.monotonic()
                if now - last_alive >= 10 and all(t.connected.is_set() for t in self.totems):
                    self.s.alive_file.touch()
                    last_alive = now
                for i, t in enumerate(self.totems):
                    if now >= next_hb[i]:
                        t.publish_status("online")
                        next_hb[i] += self.s.heartbeat_s
                i = min(range(len(self.totems)), key=lambda k: due[k])
                wait = due[i] - now
                if wait > 0:
                    self._stop.wait(min(wait, 1.0))
                    continue
                totem = self.totems[i]
                late = int(-wait // period)  # R8: quadros que passaram do horário são descartados
                if late:
                    totem.events_dropped += late
                    due[i] += late * period
                    continue
                if self._publish_one(totem, next(feeds[i])):
                    self.published += 1
                else:
                    totem.events_dropped += 1
                due[i] += period
                if self.s.max_events and self.published >= self.s.max_events:
                    break
        finally:
            for t in self.totems:
                t.shutdown()
        return 0


def wait_for_data(s: EdgeSettings, stop: threading.Event, every_s: float = 60.0) -> bool:
    """Num clone novo, o manifesto (spec 001) e os pesos (spec 002) só existem depois do
    bootstrap. Em vez de reiniciar em loop, espera e avisa no log."""
    from limiar.embeddings.weights import load_manifest, models_dir

    weights = models_dir() / load_manifest()[s.backbone].file
    while not stop.is_set():
        missing = [str(p) for p in (s.manifest, weights) if not p.is_file()]
        if not missing:
            return True
        log.warning("esperando os dados do bootstrap: %s", ", ".join(missing))
        stop.wait(every_s)
    return False


def main() -> int:
    logging.basicConfig(level=os.environ.get("LIMIAR_LOG_LEVEL", "INFO"),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    s = EdgeSettings()
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    fake = os.environ.get("LIMIAR_EDGE_FAKE_ENCODER") == "1"
    if not fake and not wait_for_data(s, stop):
        return 0
    if fake:  # só para testes de processo (sinais)
        from limiar.edge.fake import FakeEncoder

        encoder = FakeEncoder(s.backbone)
    else:
        from limiar.embeddings.encoder import load_encoder

        encoder = load_encoder(s.backbone, download=False, threads=s.threads)
    if s.api_url:
        check_champion(s.api_url, encoder.name, encoder.weights_sha256)
    sim = Simulator(s, encoder)
    signal.signal(signal.SIGTERM, lambda *_: sim.stop())
    signal.signal(signal.SIGINT, lambda *_: sim.stop())
    return sim.run()
