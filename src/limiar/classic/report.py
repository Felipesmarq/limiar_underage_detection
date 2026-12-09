"""Tabela comparativa da spec 003 (R11), montada a partir dos runs do MLflow (Art. 6.3)."""

from __future__ import annotations

import math
from pathlib import Path

import mlflow
import pandas as pd

EXPERIMENTS = ("01-baseline", "02-comparacao-modelos", "03-otimizacao-hiperparametros")
PRIMARY = {"idade": ("mae", "MAE"), "menor18": ("f2_op", "F2@recall 0,99")}


def _fmt(v, std=None) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "—"
    return f"{v:.3f}" if std is None or math.isnan(std) else f"{v:.3f} ± {std:.3f}"


def _get(row: pd.Series, key: str):
    v = row.get(f"metrics.{key}")
    return None if v is None or pd.isna(v) else float(v)


def collect(dados: str) -> pd.DataFrame:
    runs = mlflow.search_runs(
        experiment_names=list(EXPERIMENTS),
        filter_string=f"tags.spec = '003' and tags.dados = '{dados}'",
        order_by=["attributes.start_time DESC"],
    )
    if runs.empty:
        return runs
    keep = runs["tags.tipo"].isin(["avaliacao", "final"]) & runs["tags.mlflow.parentRunId"].isna()
    runs = runs[keep]
    # A rodada mais recente de cada (experimento, tipo, tarefa, família, origem).
    runs = runs.drop_duplicates(subset=["experiment_id", "tags.tipo", "tags.tarefa", "tags.familia", "tags.origem"])
    return runs


def write_report(path: Path, dados: str = "reais") -> Path:
    runs = collect(dados)
    lines = [
        "# Spec 003 — comparação dos modelos clássicos",
        "",
        f"Gerado a partir do MLflow (dados: **{dados}**). Cada número tem o `run_id` do run de origem (Art. 6.3).",
        "",
    ]
    if runs.empty:
        lines.append("_Nenhum run encontrado. Rode `python -m limiar.classic.run --experiment todos`._")
    for task, (metric, label) in PRIMARY.items():
        sub = runs[runs["tags.tarefa"] == task] if not runs.empty else runs
        if sub.empty:
            continue
        lines += [
            f"## Tarefa `{task}` — métrica principal: {label}",
            "",
            "| Modelo | Origem | k-fold (média ± dp) | Teste UTKFace | FG-NET (protocolo A) | LOPO FG-NET (B) | run_id |",
            "|---|---|---|---|---|---|---|",
        ]
        order = {"baseline": 0, "padrao": 1, "final": 2}
        sub = sub.assign(_o=[order.get(o, 1) if t != "final" else 2 for o, t in zip(sub["tags.origem"], sub["tags.tipo"])])
        for _, row in sub.sort_values(["_o", "tags.familia"]).iterrows():
            origem = "final (otimizado: " + str(row.get("tags.estrategia")) + ")" if row["tags.tipo"] == "final" else row["tags.origem"]
            lines.append(
                f"| {row['tags.familia']} | {origem} "
                f"| {_fmt(_get(row, f'cv.{metric}.mean'), _get(row, f'cv.{metric}.std') or float('nan'))} "
                f"| {_fmt(_get(row, f'test.{metric}'))} | {_fmt(_get(row, f'fgnet.{metric}'))} "
                f"| {_fmt(_get(row, f'lopo.{metric}'))} | `{row['run_id'][:8]}` |"
            )
        lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
