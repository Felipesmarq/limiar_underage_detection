"""Registro do modelo da spec 004 (R18): a seed com maior F2@18 na **validação** de uma configuração.

Uso:
    python -m limiar.experiments.register [--config F] [--name limiar-multitask]

Só registra uma versão nova no Model Registry. Promover a `champion` é tarefa da spec 007.
"""

from __future__ import annotations

import argparse
import os

import mlflow

from limiar.config import CONFIGS

REGISTERED_NAME = "limiar-multitask"
SELECTION_METRIC = "val.h18.f2_op"


def best_seed_run(config: str, dados: str = "reais") -> tuple[str, float]:
    cfg = CONFIGS[config]
    parents = mlflow.search_runs(
        experiment_names=[cfg.experiment],
        filter_string=f"tags.mlflow.runName = '{config}' and tags.dados = '{dados}' and tags.protocolo = 'A'",
        order_by=["attributes.start_time DESC"],
        max_results=1,
    )
    if parents.empty:
        raise SystemExit(f"nenhum run de {config} ({dados}); rode antes: python -m limiar.experiments.run")
    children = mlflow.search_runs(
        experiment_names=[cfg.experiment],
        filter_string=f"tags.mlflow.parentRunId = '{parents.iloc[0]['run_id']}'",
    )
    col = f"metrics.{SELECTION_METRIC}"
    best = children.sort_values([col, "tags.mlflow.runName"], ascending=[False, True]).iloc[0]
    return best["run_id"], float(best[col])


def register(config: str, name: str = REGISTERED_NAME, dados: str = "reais") -> tuple[str, str, float]:
    run_id, value = best_seed_run(config, dados)
    mv = mlflow.register_model(f"runs:/{run_id}/model", name, tags={"config": config, "criterio": SELECTION_METRIC})
    return str(mv.version), run_id, value


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="F")
    ap.add_argument("--name", default=REGISTERED_NAME)
    ap.add_argument("--dados", default="reais", choices=["reais", "sinteticos"])
    ap.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    args = ap.parse_args(argv)
    mlflow.set_tracking_uri(args.tracking_uri)
    version, run_id, value = register(args.config, args.name, args.dados)
    print(f"{args.name} versão {version}: run {run_id} ({SELECTION_METRIC} = {value:.4f})")


if __name__ == "__main__":
    main()
