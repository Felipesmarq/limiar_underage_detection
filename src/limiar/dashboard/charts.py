"""Gráficos Altair do dashboard (spec 009, plan §2): uma série, um eixo, tooltip sempre."""

from __future__ import annotations

import altair as alt
import pandas as pd

SERIES = "#2a78d6"  # slot 1 do esquema de cores de referência
REFERENCE = "#8a8984"  # linha de referência: cinza recessivo
TARGET_FALSE_ADULT = 0.01  # recall 0,99 (ADR 0006)


def false_adult_bars(df: pd.DataFrame) -> alt.Chart:
    base = alt.Chart(df).encode(
        x=alt.X("cabeca:N", sort=alt.SortField("ordem"), title="Cabeça (menor de T anos)"),
    )
    bars = base.mark_bar(color=SERIES, cornerRadiusTopLeft=4, cornerRadiusTopRight=4, size=28).encode(
        y=alt.Y("falso_adulto:Q", title="Taxa de falso adulto", axis=alt.Axis(format="%")),
        tooltip=[alt.Tooltip("cabeca:N", title="Cabeça"),
                 alt.Tooltip("falso_adulto:Q", title="Falso adulto", format=".1%"),
                 alt.Tooltip("menores:Q", title="Menores na janela")],
    )
    rule = alt.Chart(pd.DataFrame({"alvo": [TARGET_FALSE_ADULT]})).mark_rule(
        color=REFERENCE, strokeDash=[4, 4], strokeWidth=1.5
    ).encode(y="alvo:Q", tooltip=[alt.Tooltip("alvo:Q", title="Alvo (recall 0,99)", format=".0%")])
    return (bars + rule).properties(height=260)


def per_minute_line(df: pd.DataFrame) -> alt.Chart:
    return alt.Chart(df).mark_line(color=SERIES, strokeWidth=2, point=alt.OverlayMarkDef(size=40, color=SERIES)).encode(
        x=alt.X("minuto:T", title=None),
        y=alt.Y("predicoes:Q", title="Predições por minuto"),
        tooltip=[alt.Tooltip("minuto:T", title="Minuto", format="%H:%M"), alt.Tooltip("predicoes:Q", title="Predições")],
    ).properties(height=220)
