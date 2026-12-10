"""Spec 009: transformações (CA1) e páginas com AppTest (CA2 e CA3)."""

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from dashboard_fakes import LIVE, NOW, PREDS
from limiar.dashboard import views


def test_rejection_rate_and_kpis():
    assert views.rejection_rate(LIVE) == pytest.approx(0.10)
    assert views.rejection_rate({"n_events": 0, "n_rejected": 0}) is None
    k = views.kpis(LIVE)
    assert k["Rejeição"] == "10.0%" and k["Latência p50/p95"] == "42.0 s / 75.0 s"
    assert k["MAE"] == "4.80 anos"
    assert views.kpis({**LIVE, "latency_ms_p50": None, "mae": None})["MAE"] == "—"


def test_heads_table_and_false_adult_frame():
    t = views.heads_table(LIVE)
    assert list(t["Cabeça"]) == ["< 12", "< 18"]  # ordenado pelo limiar
    assert t.iloc[0]["Recall"] == "—" and t.iloc[1]["Falso adulto"] == "5.0%"
    fa = views.false_adult_frame(LIVE)
    assert list(fa["cabeca"]) == ["< 18"]  # a cabeça 12 não tem menores: fica fora do gráfico


def test_per_minute_fills_gaps():
    df = views.per_minute(PREDS, now=NOW)
    assert list(df["predicoes"]) == [1, 0, 2, 0]  # 21:57 (1), 21:58 (0), 21:59 (2), 22:00 (agora, 0)
    assert views.per_minute([]).empty


def test_devices_table_never_color_only():
    t = views.devices_table(LIVE["devices"])
    assert list(t["Estado"]) == ["🟢 online", "⚪ desconhecido"]
    assert t.iloc[1]["Local"] == "—"


def _page(fn: str, api: str | None = "FakeApi") -> AppTest:
    script = "import streamlit as st\nfrom dashboard_fakes import FakeApi, DownApi\n"
    if api:
        script += f"st.session_state['api'] = {api}()\n"
    script += f"from limiar.dashboard.pages import {fn}\n{fn}()\n"
    at = AppTest.from_string(script, default_timeout=30)
    at.run()
    assert not at.exception, at.exception
    return at


def test_live_page_renders_with_fake_api():
    at = _page("page_live")
    assert [m.label for m in at.metric] == ["Eventos/min", "Aceitos", "Rejeição", "Latência p50/p95", "MAE"]
    assert any("v2" in m.value for m in at.markdown)
    assert len(at.dataframe) == 2 and not at.warning


def test_live_page_warns_when_api_is_down():
    at = _page("page_live", api="DownApi")
    assert at.warning and "não respondeu" in at.warning[0].value and not at.metric


def test_results_and_about_pages(tmp_path, monkeypatch):
    at = _page("page_results", api=None)  # não depende da API
    assert at.title[0].value == "Resultados"
    assert _page("page_about", api=None).title[0].value == "Sobre"


def test_results_page_only_shows_eda_charts():
    """CA3: as únicas imagens vêm de reports/figuras/eda (gráficos, sem rostos)."""
    import inspect

    from limiar.dashboard import pages

    src = inspect.getsource(pages)
    assert src.count("st.image(") + src.count(".image(") == 1 and '"figuras" / "eda"' in src
    assert "data/" not in src and "interim" not in src
