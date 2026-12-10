"""Transformações puras: respostas da API → tabelas e indicadores (spec 009, CA1)."""

from __future__ import annotations

from datetime import datetime

import pandas as pd

STATUS_LABEL = {"online": "🟢 online", "offline": "🔴 offline", "unknown": "⚪ desconhecido"}
DASH = "—"


def pct(x: float | None, digits: int = 1) -> str:
    return DASH if x is None else f"{100 * x:.{digits}f}%"


def num(x: float | None, digits: int = 2) -> str:
    return DASH if x is None else f"{x:.{digits}f}"


def rejection_rate(live: dict) -> float | None:
    received = live["n_events"] + live["n_rejected"]
    return live["n_rejected"] / received if received else None


def kpis(live: dict) -> dict[str, str]:
    return {
        "Eventos/min": num(live.get("events_per_minute"), 2),
        "Aceitos": f"{live['n_events']}",
        "Rejeição": pct(rejection_rate(live)),
        "Latência p50/p95": (f"{num((live.get('latency_ms_p50') or 0) / 1000, 1)} s / "
                               f"{num((live.get('latency_ms_p95') or 0) / 1000, 1)} s")
        if live.get("latency_ms_p50") is not None else DASH,
        "MAE": DASH if live.get("mae") is None else f"{live['mae']:.2f} anos",
    }


def heads_table(live: dict) -> pd.DataFrame:
    rows = [
        {
            "Cabeça": f"< {h['threshold_age']}",
            "Menores": h["n_minor_true"],
            "Adultos": h["n_adult_true"],
            "Recall": pct(h.get("recall")),
            "Falso adulto": pct(h.get("false_adult_rate")),
            "Precisão": pct(h.get("precision")),
            "F2": num(h.get("f2"), 3),
        }
        for h in sorted(live.get("heads", []), key=lambda h: h["threshold_age"])
    ]
    return pd.DataFrame(rows, columns=["Cabeça", "Menores", "Adultos", "Recall", "Falso adulto", "Precisão", "F2"])


def false_adult_frame(live: dict) -> pd.DataFrame:
    """Dados do gráfico: só as cabeças que têm menores na janela (senão a taxa não existe)."""
    rows = [{"cabeca": f"< {h['threshold_age']}", "ordem": h["threshold_age"], "falso_adulto": h["false_adult_rate"],
             "menores": h["n_minor_true"]}
            for h in live.get("heads", []) if h.get("false_adult_rate") is not None]
    return pd.DataFrame(rows, columns=["cabeca", "ordem", "falso_adulto", "menores"]).sort_values("ordem")


def per_minute(predictions: list[dict], now: datetime | None = None) -> pd.DataFrame:
    """Predições por minuto (minutos sem predição entram com zero, para a linha não mentir)."""
    if not predictions:
        return pd.DataFrame(columns=["minuto", "predicoes"])
    t = pd.to_datetime([p["predicted_at"] for p in predictions], utc=True).floor("min")
    counts = pd.Series(1, index=t).groupby(level=0).sum()
    end = pd.Timestamp(now).floor("min") if now is not None else counts.index.max()
    full = pd.date_range(counts.index.min(), max(end, counts.index.max()), freq="min", tz="UTC")
    s = counts.reindex(full, fill_value=0)
    return pd.DataFrame({"minuto": s.index, "predicoes": s.to_numpy()})


def devices_table(devices: list[dict]) -> pd.DataFrame:
    rows = [
        {
            "Totem": d["device_id"],
            "Estado": STATUS_LABEL.get(d["status"], d["status"]),
            "Local": d.get("site_label") or DASH,
            "Último evento": d.get("last_event_at") or DASH,
            "Eventos na janela": d.get("events_in_window", 0),
        }
        for d in devices
    ]
    return pd.DataFrame(rows, columns=["Totem", "Estado", "Local", "Último evento", "Eventos na janela"])
