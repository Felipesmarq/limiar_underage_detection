"""DAG `batch_inference` (spec 007, R6; ADRs 0004 e 0009): eventos pendentes → API → ml.prediction.

Uso (o Airflow chama a cada minuto):
    python -m limiar.pipeline.batch_inference --dag-run-id <id>
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np
import psycopg

from limiar.settings import database_url

log = logging.getLogger("limiar.batch_inference")
BATCH_SIZE = 256
MAX_BATCHES = 8

_PENDING = """
SELECT event_id::text, embedding_dim, embedding, received_at
FROM ml.v_pending_event
WHERE backbone = %(backbone)s AND backbone_weights_sha256 = %(sha)s
ORDER BY received_at, event_id
LIMIT %(limit)s
"""


class HttpApi:
    """Cliente da API (spec 008) por HTTP. Devolve (status, json)."""

    def __init__(self, base_url: str, timeout: float = 30.0):
        self.base, self.timeout = base_url.rstrip("/"), timeout

    def _call(self, method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.base + path, data=data, method=method,
                                     headers={"content-type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:  # noqa: S310 (URL da configuração)
                return r.status, json.load(r)
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read() or b"{}")

    def get_model(self) -> tuple[int, dict]:
        return self._call("GET", "/v1/model")

    def predict_batch(self, items: list[dict]) -> tuple[int, dict]:
        return self._call("POST", "/v1/predict/batch", {"items": items})


@dataclass
class Summary:
    batches: int = 0
    predicted: int = 0
    failed_events: int = 0
    stopped: str | None = None
    batch_ids: list[str] = field(default_factory=list)


def _f32(x: float) -> float:
    return float(np.float32(x))


def _save_success(cur, batch_id: str, rows: list[tuple], resp: dict) -> int:
    model, received = resp["model"], {r[0]: r[3] for r in rows}
    now = datetime.now(timezone.utc)
    inserted = 0
    for res in resp["results"]:
        cur.execute(
            "INSERT INTO ml.prediction (event_id, batch_id, model_name, model_version, model_run_id, predicted_age,"
            " predicted_at, latency_ms) VALUES (%s,%s,%s,%s,%s,%s,%s,%s)"
            " ON CONFLICT (event_id, model_name, model_version) DO NOTHING RETURNING prediction_id",
            (res["event_id"], batch_id, model["name"], model["version"], model["run_id"], res["predicted_age"],
             now, (now - received[res["event_id"]]).total_seconds() * 1000),
        )
        row = cur.fetchone()
        if row is None:  # já existia (reexecução): nada a fazer
            continue
        inserted += 1
        for h in res["heads"]:
            p, t = _f32(h["probability"]), _f32(h["operating_threshold"])
            # A restrição ck_is_minor_consistent compara em REAL: recalcula em float32.
            cur.execute("INSERT INTO ml.prediction_head VALUES (%s,%s,%s,%s,%s)",
                        (row[0], h["threshold_age"], p, t, p >= t))
    return inserted


def run(api, db_url: str, dag_run_id: str, batch_size: int = BATCH_SIZE, max_batches: int = MAX_BATCHES) -> Summary:
    s = Summary()
    status, model = api.get_model()
    if status == 503:
        s.stopped = "sem champion"
        log.info("sem modelo champion na API; nada a fazer")
        return s
    if status != 200:
        raise RuntimeError(f"GET /v1/model respondeu {status}: {model}")
    key = {"backbone": model["backbone"], "sha": model["weights_sha256"], "limit": batch_size}

    with psycopg.connect(db_url, autocommit=True) as conn:
        for _ in range(max_batches):
            rows = conn.execute(_PENDING, key).fetchall()
            if not rows:
                break
            batch_id = str(uuid.uuid4())
            s.batches += 1
            s.batch_ids.append(batch_id)
            conn.execute("INSERT INTO ml.inference_batch (batch_id, dag_run_id, n_events, status)"
                         " VALUES (%s,%s,%s,'running')", (batch_id, dag_run_id, len(rows)))
            items = [{"event_id": r[0], "backbone": model["backbone"], "weights_sha256": model["weights_sha256"],
                      "embedding_dim": r[1], "embedding": list(r[2])} for r in rows]
            code, resp = api.predict_batch(items)
            with conn.transaction(), conn.cursor() as cur:
                if code == 200:
                    s.predicted += _save_success(cur, batch_id, rows, resp)
                    cur.execute("UPDATE ml.inference_batch SET status='success', finished_at=now() WHERE batch_id=%s",
                                (batch_id,))
                    continue
                if code == 422 and resp.get("invalid_items"):
                    for it in resp["invalid_items"]:  # ADR 0009: tira da fila só os culpados
                        cur.execute(
                            "INSERT INTO ml.prediction_failure (event_id, batch_id, model_name, model_version, reason,"
                            " detail) VALUES (%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING",
                            (items[it["index"]]["event_id"], batch_id, model["name"], model["version"],
                             it["reason"], it.get("detail")),
                        )
                        s.failed_events += 1
                cur.execute("UPDATE ml.inference_batch SET status='failed', finished_at=now(), error=%s"
                            " WHERE batch_id=%s", (f"HTTP {code}: {resp.get('title', '')}"[:500], batch_id))
            if code != 422:  # 409/503: o champion mudou no meio; a próxima execução recomeça
                s.stopped = f"HTTP {code}"
                break
    log.info("lotes %d | predições %d | falhas %d%s", s.batches, s.predicted, s.failed_events,
             f" | parou: {s.stopped}" if s.stopped else "")
    return s


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dag-run-id", default=f"manual-{uuid.uuid4().hex[:8]}")
    ap.add_argument("--api-url", default=os.environ.get("LIMIAR_API_URL", "http://api:8000"))
    ap.add_argument("--max-batches", type=int, default=MAX_BATCHES)
    args = ap.parse_args(argv)
    logging.basicConfig(level="INFO", format="%(levelname)s %(name)s: %(message)s")
    run(HttpApi(args.api_url), database_url(), args.dag_run_id, max_batches=args.max_batches)
    return 0


if __name__ == "__main__":
    sys.exit(main())
