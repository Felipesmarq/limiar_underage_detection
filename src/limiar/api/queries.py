"""Consultas de /v1/predictions, /v1/metrics/live e /v1/devices (spec 008, R8–R10)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import psycopg
from psycopg.rows import dict_row


_PREDICTIONS = """
SELECT p.prediction_id, p.event_id::text AS event_id, e.device_id, e.received_at, p.predicted_at,
       p.latency_ms, p.model_name, p.model_version, p.predicted_age, e.label_age,
       COALESCE(json_agg(json_build_object(
           'threshold_age', h.threshold_age, 'probability', h.probability,
           'operating_threshold', h.operating_threshold, 'is_minor', h.is_minor)
           ORDER BY h.threshold_age) FILTER (WHERE h.prediction_id IS NOT NULL), '[]') AS heads
FROM ml.prediction p
JOIN raw.embedding_event e ON e.event_id = p.event_id
LEFT JOIN ml.prediction_head h ON h.prediction_id = p.prediction_id
WHERE (%(device_id)s::text IS NULL OR e.device_id = %(device_id)s::text)
  AND (%(since)s::timestamptz IS NULL OR p.predicted_at >= %(since)s::timestamptz)
  AND (%(until)s::timestamptz IS NULL OR p.predicted_at < %(until)s::timestamptz)
GROUP BY p.prediction_id, e.event_id
HAVING NOT %(only_minor)s::boolean
    OR bool_or(h.is_minor AND (%(threshold_age)s::int IS NULL OR h.threshold_age = %(threshold_age)s::int))
ORDER BY p.predicted_at DESC, p.prediction_id DESC
LIMIT %(limit)s
"""

_DEVICES = """
SELECT d.device_id, d.site_label, COALESCE(d.last_status, 'unknown') AS status, d.last_status_at,
       (SELECT max(e.received_at) FROM raw.embedding_event e WHERE e.device_id = d.device_id) AS last_event_at,
       (SELECT count(*) FROM raw.embedding_event e
         WHERE e.device_id = d.device_id AND e.received_at >= %(start)s) AS events_in_window
FROM raw.device d
ORDER BY d.device_id
"""

_OPERATION = """
SELECT
  (SELECT count(*) FROM raw.embedding_event WHERE received_at >= %(start)s) AS n_events,
  (SELECT count(*) FROM raw.embedding_event WHERE received_at >= %(start)s AND label_age IS NOT NULL) AS n_labeled,
  (SELECT count(*) FROM raw.rejected_message WHERE received_at >= %(start)s) AS n_rejected,
  (SELECT count(*) FROM ml.prediction WHERE predicted_at >= %(start)s) AS n_predicted,
  (SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY latency_ms)
     FROM ml.prediction WHERE predicted_at >= %(start)s AND latency_ms IS NOT NULL) AS p50,
  (SELECT percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms)
     FROM ml.prediction WHERE predicted_at >= %(start)s AND latency_ms IS NOT NULL) AS p95
"""

# Qualidade: só o champion atual (contrato) e só eventos rotulados (simulação).
_MAE = """
SELECT avg(abs(p.predicted_age - e.label_age)) AS mae
FROM ml.prediction p JOIN raw.embedding_event e ON e.event_id = p.event_id
WHERE e.label_age IS NOT NULL AND e.received_at >= %(start)s
  AND p.model_name = %(name)s AND p.model_version = %(version)s
"""

_HEAD_COUNTS = """
SELECT threshold_age, outcome, count(*) AS n
FROM ml.v_labeled_head_outcome
WHERE received_at >= %(start)s AND model_name = %(name)s AND model_version = %(version)s
GROUP BY threshold_age, outcome
"""


def _div(a: float, b: float) -> float | None:
    return a / b if b else None


def fbeta(precision: float, recall: float, beta: float = 2.0) -> float:
    """Igual a limiar.evaluation.metrics.fbeta; repetido aqui para a imagem da API não
    precisar do scikit-learn (que aquele módulo importa)."""
    if not (precision > 0 and recall > 0):
        return 0.0
    b2 = beta * beta
    return (1 + b2) * precision * recall / (b2 * precision + recall)


def list_predictions(url: str, *, device_id=None, since=None, until=None, threshold_age=None,
                     only_minor=False, limit=100) -> list[dict]:
    params = dict(device_id=device_id, since=since, until=until, threshold_age=threshold_age,
                  only_minor=bool(only_minor), limit=limit)
    with psycopg.connect(url, row_factory=dict_row) as conn:
        rows = conn.execute(_PREDICTIONS, params).fetchall()
    return [
        {
            "prediction_id": r["prediction_id"], "event_id": r["event_id"], "device_id": r["device_id"],
            "received_at": r["received_at"], "predicted_at": r["predicted_at"], "latency_ms": r["latency_ms"],
            "model": {"name": r["model_name"], "version": r["model_version"]},
            "predicted_age": r["predicted_age"], "heads": r["heads"], "label_age": r["label_age"],
        }
        for r in rows
    ]


def list_devices(url: str, window_start: datetime | None = None) -> list[dict]:
    start = window_start or datetime.now(timezone.utc) - timedelta(minutes=60)
    with psycopg.connect(url, row_factory=dict_row) as conn:
        return conn.execute(_DEVICES, {"start": start}).fetchall()


def head_metrics_from_counts(T: int, counts: dict[str, int]) -> dict:
    tp, fn, fp, tn = (counts.get(k, 0) for k in ("TP", "FN", "FP", "TN"))
    recall, precision = _div(tp, tp + fn), _div(tp, tp + fp)
    f2 = fbeta(precision or 0.0, recall or 0.0) if recall is not None and precision is not None else None
    return {
        "threshold_age": T, "n_minor_true": tp + fn, "n_adult_true": fp + tn,
        "recall": recall, "false_adult_rate": _div(fn, tp + fn), "precision": precision, "f2": f2,
    }


def live_metrics(url: str, window_minutes: int, champion: tuple[str, str, list[int]] | None,
                 now: datetime | None = None) -> dict:
    end = now or datetime.now(timezone.utc)
    start = end - timedelta(minutes=window_minutes)
    with psycopg.connect(url, row_factory=dict_row) as conn:
        op = conn.execute(_OPERATION, {"start": start}).fetchone()
        mae, heads = None, []
        if champion is not None:
            name, version, thresholds = champion
            q = {"start": start, "name": name, "version": version}
            mae = conn.execute(_MAE, q).fetchone()["mae"]
            counts: dict[int, dict[str, int]] = {}
            for r in conn.execute(_HEAD_COUNTS, q).fetchall():
                counts.setdefault(r["threshold_age"], {})[r["outcome"]] = r["n"]
            heads = [head_metrics_from_counts(T, counts.get(T, {})) for T in thresholds]
        devices = conn.execute(_DEVICES, {"start": start}).fetchall()
    return {
        "window_start": start, "window_end": end,
        "n_events": op["n_events"], "n_predicted": op["n_predicted"], "n_rejected": op["n_rejected"],
        "n_labeled": op["n_labeled"], "events_per_minute": op["n_events"] / window_minutes,
        "latency_ms_p50": op["p50"], "latency_ms_p95": op["p95"],
        "mae": None if mae is None else float(mae), "heads": heads, "devices": devices,
    }


def db_ok(url: str) -> bool:
    try:
        with psycopg.connect(url, connect_timeout=3) as conn:
            conn.execute("SELECT 1")
        return True
    except psycopg.Error:
        return False
