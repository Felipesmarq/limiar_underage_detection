"""Páginas do dashboard (spec 009). O app.py só configura e navega."""

from __future__ import annotations

import os
from pathlib import Path

import streamlit as st

from limiar.dashboard import charts, views
from limiar.dashboard.client import ApiClient, ApiUnavailable

REPORTS = Path(os.environ.get("LIMIAR_REPORTS_DIR", Path(__file__).resolve().parents[3] / "reports"))
WINDOWS = {"15 min": 15, "1 h": 60, "4 h": 240}


def api() -> ApiClient:
    """Cliente injetável: os testes põem um falso em st.session_state["api"]."""
    if "api" not in st.session_state:
        st.session_state["api"] = ApiClient()
    return st.session_state["api"]


# ---------------------------------------------------------------------------------------
def page_live() -> None:
    st.title("Ao vivo")
    st.caption("Totens simulados → MQTT → ingestor → inferência em lote a cada minuto → API. "
               "A qualidade é medida só nos eventos rotulados da simulação e só para o modelo champion.")
    label = st.radio("Janela", list(WINDOWS), index=1, horizontal=True)
    live_panel(WINDOWS[label])


@st.fragment(run_every="10s")
def live_panel(window: int) -> None:
    client = api()
    try:
        health, model = client.health(), client.model()
        live, preds = client.live(window), client.predictions(1000)
    except ApiUnavailable as e:
        st.warning(f"A API não respondeu: {e}. Os resultados dos experimentos continuam na página Resultados.")
        return

    c1, c2, c3 = st.columns(3)
    c1.markdown(f"**API:** {'✅ ok' if health['status'] == 'ok' else '⚠️ degraded'}")
    c2.markdown(f"**Banco:** {'✅ ok' if health['db'] == 'ok' else '❌ erro'}")
    if model:
        c3.markdown(f"**Champion:** `{model['name']}` v{model['version']} · {model['backbone']}")
    else:
        c3.markdown("**Champion:** ⚠️ nenhum ainda (a DAG `train_models` promove)")

    cols = st.columns(5)
    helps = {"MAE": "Erro absoluto médio da idade, só nos eventos rotulados da simulação",
             "Rejeição": "Mensagens rejeitadas pelo ingestor ÷ mensagens recebidas",
             "Latência p50/p95": "Do recebimento do evento à predição gravada"}
    for col, (name, value) in zip(cols, views.kpis(live).items()):
        col.metric(name, value, help=helps.get(name))

    st.subheader("Qualidade por cabeça de menoridade")
    st.caption("Falso adulto = menor classificado como adulto. O ponto de operação foi escolhido na validação "
               "para recall de 0,99, ou seja, falso adulto de 1% (linha tracejada).")
    left, right = st.columns([3, 2])
    fa = views.false_adult_frame(live)
    with left:
        if fa.empty:
            st.info("Ainda não há eventos rotulados com predição do champion nesta janela.")
        else:
            st.altair_chart(charts.false_adult_bars(fa), use_container_width=True)
    with right:
        st.dataframe(views.heads_table(live), hide_index=True, use_container_width=True)

    st.subheader("Predições por minuto")
    pm = views.per_minute(preds)
    if pm.empty:
        st.info("Nenhuma predição ainda.")
    else:
        st.altair_chart(charts.per_minute_line(pm), use_container_width=True)

    st.subheader("Totens")
    st.dataframe(views.devices_table(live["devices"]), hide_index=True, use_container_width=True)


# ---------------------------------------------------------------------------------------
def page_results() -> None:
    st.title("Resultados")
    st.caption("Gerados pelo pipeline a partir do MLflow. Cada número tem o run_id do run de origem (Art. 6).")
    st.subheader("Análise exploratória (spec 001)")
    figs = sorted((REPORTS / "figuras" / "eda").glob("*.png"))
    if not figs:
        st.info(f"Sem figuras em {REPORTS / 'figuras' / 'eda'} (rode `python -m limiar.eda`).")
    for i in range(0, len(figs), 2):
        for col, f in zip(st.columns(2), figs[i:i + 2]):
            col.image(str(f), caption=f.stem.replace("_", " "))
    for title, name in (("Modelos clássicos (spec 003)", "comparacao_003.md"),
                        ("Reprodução do paper — hipóteses (spec 004)", "hipoteses_004.md"),
                        ("Reprodução do paper — rodada 1, 20 épocas (ADR 0012)", "hipoteses_004_rodada1_20epocas.md")):
        path = REPORTS / "tabelas" / name
        with st.expander(title, expanded=name == "hipoteses_004.md"):
            st.markdown(path.read_text(encoding="utf-8") if path.is_file() else f"_Arquivo `{name}` ainda não gerado._")


def page_about() -> None:
    st.title("Sobre")
    st.markdown(
        """
**Limiar** é um experimento acadêmico (Aprendizado de Máquina, CESAR School): uma releitura de
*Underage Detection through a Multi-Task and MultiAge Approach for Screening Minors in Unconstrained
Imagery* (Gaul et al., 2025) com um pipeline completo de MLOps rodando em CPU.

- **Não é um produto de verificação de idade.** Estimativa facial de idade erra, principalmente
  perto dos limiares e em grupos pouco representados nos dados. Decisões sobre pessoas reais exigem
  revisão humana.
- **Privacidade desde o projeto.** O totem (simulado) transforma a imagem em um vetor numérico e
  publica só o vetor. Nenhum serviço depois dele recebe ou guarda imagens, e este dashboard não mostra
  rostos.
- **A idade real só existe na simulação.** Os totens usam imagens de um conjunto público rotulado
  (UTKFace, split `stream`), e por isso dá para medir recall e taxa de falso adulto ao vivo.
- **Ponto de operação.** Cada cabeça decide "menor de T anos" com um limiar escolhido na validação para
  recall de 0,99: aceita mais falsos alarmes para errar pouco no erro mais grave, o falso adulto.
"""
    )
