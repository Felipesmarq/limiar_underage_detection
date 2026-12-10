"""Registro e promoção do champion (spec 007, R5). Decide só pela validação (Art. 4).

Uso:
    python -m limiar.pipeline.promote [--config F]
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from dataclasses import dataclass

import mlflow

from limiar.config import CONFIGS
from limiar.experiments.register import SELECTION_METRIC, best_seed_run

log = logging.getLogger("limiar.promote")
ALIAS = "champion"
REGISTERED_NAME = "limiar-multitask"


@dataclass
class Decision:
    promoted: bool
    version: str  # a versão que fica como champion
    candidate_value: float  # F2@18 de validação do candidato desta rodada
    champion_value: float | None  # o do champion anterior (None se não havia)
    reason: str


def _run_metric(client: mlflow.MlflowClient, run_id: str) -> float:
    return float(client.get_run(run_id).data.metrics[SELECTION_METRIC])


def promote(config: str = "F", name: str = REGISTERED_NAME, dados: str = "reais") -> Decision:
    client = mlflow.MlflowClient()
    run_id, value = best_seed_run(config, dados)

    try:  # já registrado? reaproveita a versão em vez de criar outra
        versions = client.search_model_versions(f"name = '{name}' and run_id = '{run_id}'")
    except mlflow.exceptions.MlflowException:
        versions = []
    if versions:
        version = str(max(int(v.version) for v in versions))
    else:
        version = str(mlflow.register_model(f"runs:/{run_id}/model", name,
                                            tags={"config": config, "criterio": SELECTION_METRIC}).version)

    try:
        current = client.get_model_version_by_alias(name, ALIAS)
    except mlflow.exceptions.MlflowException:
        current = None

    # O champion é a versão registrada desta configuração com o maior F2@18 de VALIDAÇÃO.
    # Comparar só o candidato novo com o champion da vez deixaria uma versão antiga e melhor
    # de fora (foi o que aconteceu com a v1 × v2: a v2 entrou só porque não havia champion).
    # Versões de outra configuração (outro backbone) ficam fora: o edge-sim usa um backbone só.
    scored = []
    for v in client.search_model_versions(f"name = '{name}'"):
        if v.tags.get("config", config) != config:
            continue
        try:
            scored.append((_run_metric(client, v.run_id), int(v.version)))
        except KeyError:  # versão sem a métrica de validação: não concorre
            continue
    best_value, best_version = max(scored)  # empate: a versão mais nova
    best = str(best_version)
    champ_value = _run_metric(client, current.run_id) if current is not None else None

    ranking = ", ".join(f"v{ver} {val:.4f}" for val, ver in sorted(scored, key=lambda s: -s[1]))
    if current is not None and str(current.version) == best:
        decision = Decision(False, best, value, champ_value,
                            f"v{best} já é a versão com o maior {SELECTION_METRIC} de validação ({ranking})")
    else:
        before = "não havia champion" if current is None else f"antes: v{current.version} {champ_value:.4f}"
        decision = Decision(True, best, value, champ_value,
                            f"maior {SELECTION_METRIC} de validação entre as versões de {config} ({ranking}); {before}")

    if decision.promoted:
        client.set_registered_model_alias(name, ALIAS, best)
        client.set_model_version_tag(name, best, "promovido_por", decision.reason[:500])
    log.info("%s v%s: %s (%s)", name, best, "promovido a champion" if decision.promoted else "mantido",
             decision.reason)
    return decision


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.environ.get("LIMIAR_CHAMPION_CONFIG", "F"), choices=sorted(CONFIGS))
    ap.add_argument("--name", default=REGISTERED_NAME)
    ap.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    args = ap.parse_args(argv)
    logging.basicConfig(level="INFO", format="%(levelname)s %(name)s: %(message)s")
    mlflow.set_tracking_uri(args.tracking_uri)
    d = promote(args.config, args.name)
    print(f"{args.name} v{d.version}: {'promovido' if d.promoted else 'mantido'} — {d.reason}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
