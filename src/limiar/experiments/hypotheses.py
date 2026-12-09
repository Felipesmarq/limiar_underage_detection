"""Tabela das hipóteses H1–H5 da spec 004 (CA7), a partir dos runs agregados do MLflow.

Regra da spec (seção 2): uma diferença "conta" quando a média de um modelo supera a do
outro por mais de um desvio-padrão combinado, sqrt(dp_a² + dp_b²), sobre as 5 seeds.
F2 no ponto de operação (recall 0,99, limiar escolhido na validação). Para o modelo 0,
vale a decisão principal do paper, "idade predita < τ" (R9).

Uso:
    python -m limiar.experiments.hypotheses [--out reports/tabelas/hipoteses_004.md]
"""

from __future__ import annotations

import argparse
import math
import os
from dataclasses import dataclass
from pathlib import Path

import mlflow

from limiar.config import CONFIGS
from limiar.settings import REPO_ROOT

SETS = {"test": "UTKFace-teste", "fgnet": "FG-NET"}


@dataclass
class Stat:
    mean: float
    std: float
    run_id: str


class Runs:
    def __init__(self, dados: str):
        self.dados = dados
        self._cache: dict[str, dict] = {}

    def parent(self, config: str) -> dict:
        if config not in self._cache:
            df = mlflow.search_runs(
                experiment_names=[CONFIGS[config].experiment],
                filter_string=f"tags.mlflow.runName = '{config}' and tags.dados = '{self.dados}' and tags.protocolo = 'A'",
                order_by=["attributes.start_time DESC"],
                max_results=1,
            )
            self._cache[config] = {} if df.empty else df.iloc[0].to_dict()
        return self._cache[config]

    def stat(self, config: str, metric: str) -> Stat | None:
        row = self.parent(config)
        m, s = row.get(f"metrics.{metric}.mean"), row.get(f"metrics.{metric}.std")
        if m is None or (isinstance(m, float) and math.isnan(m)):
            return None
        return Stat(float(m), float(s or 0.0), row["run_id"])


def f2_key(config: str, split: str, T: int) -> str:
    rule = "_regra_idade" if CONFIGS[config].age_only else ""
    return f"{split}.h{T}{rule}.f2_op"


def beats(a: Stat, b: Stat, higher_is_better: bool = True) -> bool:
    margin = math.sqrt(a.std**2 + b.std**2)
    return (a.mean - b.mean > margin) if higher_is_better else (b.mean - a.mean > margin)


def _f(s: Stat | None) -> str:
    return "—" if s is None else f"{s.mean:.3f} ± {s.std:.3f}"


def evaluate(runs: Runs) -> list[dict]:
    out = []

    def cmp_rows(hyp, a_cfg, b_cfg, heads, kind="f2"):
        rows = []
        for split in SETS:
            for T in heads:
                a = runs.stat(a_cfg, f2_key(a_cfg, split, T) if kind == "f2" else f"{split}.age.mae")
                b = runs.stat(b_cfg, f2_key(b_cfg, split, T) if kind == "f2" else f"{split}.age.mae")
                rows.append((split, T, a, b))
                if kind != "f2":
                    break
        return rows

    # H1: F > m0 nas cabeças 12 e 15, nos dois conjuntos.
    rows = cmp_rows("H1", "F", "m0", (12, 15))
    ok = [beats(a, b) for _, _, a, b in rows if a and b]
    out.append({"id": "H1", "texto": "F supera m0 em F2 nas cabeças 12 e 15", "linhas": rows,
                 "resultado": _verdict(ok, len(rows))})

    # H2: MAE de F não é pior que o de m0 em mais de 0,3 ano.
    rows = cmp_rows("H2", "F", "m0", (None,), kind="mae")
    ok = [(a.mean - b.mean) <= 0.3 for _, _, a, b in rows if a and b]
    out.append({"id": "H2", "texto": "MAE de F ≤ MAE de m0 + 0,3 ano", "linhas": rows,
                 "resultado": _verdict(ok, len(rows))})

    # H3: ganho (F − m0) em 18 e 21 menor que em 12 e 15, em cada conjunto.
    rows, ok = [], []
    for split in SETS:
        g = {}
        for T in (12, 15, 18, 21):
            a, b = runs.stat("F", f2_key("F", split, T)), runs.stat("m0", f2_key("m0", split, T))
            rows.append((split, T, a, b))
            if a and b:
                g[T] = a.mean - b.mean
        if len(g) == 4:
            ok.append(max(g[18], g[21]) < min(g[12], g[15]))
    out.append({"id": "H3", "texto": "ganho de F sobre m0 em 18 e 21 < ganho em 12 e 15", "linhas": rows,
                 "resultado": _verdict(ok, len(SETS))})

    # H4: F6 não perde mais de 0,01 nas 4 cabeças do paper; F6 > m0 em 13 e 16.
    rows, ok = [], []
    for split in SETS:
        for T in (12, 15, 18, 21):
            a, b = runs.stat("F6", f2_key("F6", split, T)), runs.stat("F", f2_key("F", split, T))
            rows.append((split, T, a, b))
            if a and b:
                ok.append(b.mean - a.mean <= 0.01)
        for T in (13, 16):
            a, b = runs.stat("F6", f2_key("F6", split, T)), runs.stat("m0", f2_key("m0", split, T))
            rows.append((split, T, a, b))
            if a and b:
                ok.append(beats(a, b))
    out.append({"id": "H4", "texto": "F6 mantém as cabeças do paper (−0,01 no máx.; comparado a F) e supera m0 em 13 e 16",
                "linhas": rows, "resultado": _verdict(ok, 2 * 6)})

    # H5: FaRL (F) > CLIP (F-clip) em F2 nas 4 cabeças e em MAE.
    rows, ok = [], []
    for split in SETS:
        for T in (12, 15, 18, 21):
            a, b = runs.stat("F", f2_key("F", split, T)), runs.stat("F-clip", f2_key("F-clip", split, T))
            rows.append((split, T, a, b))
            if a and b:
                ok.append(beats(a, b))
        a, b = runs.stat("F", f"{split}.age.mae"), runs.stat("F-clip", f"{split}.age.mae")
        rows.append((split, "MAE", a, b))
        if a and b:
            ok.append(beats(a, b, higher_is_better=False))
    out.append({"id": "H5", "texto": "FaRL supera CLIP (F × F-clip) em F2 nas 4 cabeças e em MAE", "linhas": rows,
                "resultado": _verdict(ok, 2 * 5)})
    return out


def _verdict(ok: list[bool], expected: int) -> str:
    if len(ok) < expected:
        return f"incompleta ({len(ok)}/{expected} comparações com dados)"
    if all(ok):
        return "**confirmada**"
    if any(ok):
        return f"parcial ({sum(ok)}/{len(ok)})"
    return "**não confirmada**"


def write(path: Path, dados: str = "reais") -> Path:
    runs = Runs(dados)
    names = {"H1": ("F", "m0"), "H2": ("F", "m0"), "H3": ("F", "m0"), "H4": ("F6", "F / m0"), "H5": ("F", "F-clip")}
    lines = [
        "# Spec 004 — hipóteses H1–H5",
        "",
        f"Dados: **{dados}**. Média ± desvio-padrão de 5 seeds; F2 com recall 0,99 (limiar da validação). "
        "Para m0, a decisão do paper (idade predita < τ). Uma diferença conta quando passa de um desvio-padrão combinado.",
        "",
    ]
    for h in evaluate(runs):
        a_name, b_name = names[h["id"]]
        lines += [f"## {h['id']} — {h['texto']}: {h['resultado']}", "",
                  f"| Conjunto | Cabeça | {a_name} | {b_name} | runs |", "|---|---|---|---|---|"]
        for split, T, a, b in h["linhas"]:
            ids = " / ".join(f"`{s.run_id[:8]}`" for s in (a, b) if s)
            lines.append(f"| {SETS[split]} | {T if T is not None else 'MAE'} | {_f(a)} | {_f(b)} | {ids} |")
        lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "reports" / "tabelas" / "hipoteses_004.md")
    ap.add_argument("--dados", default="reais", choices=["reais", "sinteticos"])
    ap.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    args = ap.parse_args(argv)
    mlflow.set_tracking_uri(args.tracking_uri)
    print(write(args.out, args.dados))


if __name__ == "__main__":
    main()
