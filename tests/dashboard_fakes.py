"""API falsa para os testes do dashboard (respostas no formato do contrato da spec 008)."""

from datetime import datetime, timedelta, timezone

from limiar.dashboard.client import ApiUnavailable

NOW = datetime(2026, 12, 9, 22, 0, tzinfo=timezone.utc)

LIVE = {
    "window_start": (NOW - timedelta(hours=1)).isoformat(), "window_end": NOW.isoformat(),
    "n_events": 90, "n_predicted": 88, "n_rejected": 10, "n_labeled": 90, "events_per_minute": 1.5,
    "latency_ms_p50": 42000.0, "latency_ms_p95": 75000.0, "mae": 4.8,
    "heads": [
        {"threshold_age": 18, "n_minor_true": 20, "n_adult_true": 70, "recall": 0.95, "false_adult_rate": 0.05,
         "precision": 0.5, "f2": 0.80},
        {"threshold_age": 12, "n_minor_true": 0, "n_adult_true": 90},  # sem menores: métricas nulas omitidas
    ],
    "devices": [
        {"device_id": "totem-01", "site_label": "Totem simulado 01", "status": "online",
         "last_event_at": NOW.isoformat(), "events_in_window": 45},
        {"device_id": "totem-02", "status": "unknown", "events_in_window": 0},
    ],
}
PREDS = [{"predicted_at": (NOW - timedelta(minutes=m, seconds=s)).isoformat()} for m, s in ((0, 5), (0, 20), (2, 1))]


class FakeApi:
    def health(self):
        return {"status": "ok", "db": "ok", "model_loaded": True}

    def model(self):
        return {"name": "limiar-multitask", "version": "2", "backbone": "farl-vit-b16"}

    def live(self, window_minutes):
        return LIVE

    def predictions(self, limit=1000):
        return PREDS

    def devices(self):
        return LIVE["devices"]


class DownApi(FakeApi):
    def health(self):
        raise ApiUnavailable("API inacessível")
