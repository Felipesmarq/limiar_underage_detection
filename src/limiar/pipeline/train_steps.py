"""Etapas da DAG `train_models` (spec 007, R3–R4): cada uma pula se o resultado já está no MLflow.

Uso:
    python -m limiar.pipeline.train_steps --etapa {classicos,paper,protocolo_b,registrar_promover,hipoteses} [--forcar]
"""

from __future__ import annotations

import argparse
import logging
import os
import sys

import mlflow

from limiar.config import CONFIGS, EXPERIMENTS

log = logging.getLogger("limiar.train_steps")
STEPS = ("classicos", "paper", "protocolo_b", "registrar_promover", "hipoteses")


def _weights_sha(backbone: str) -> str:
    from limiar.data.embeddings import load_embeddings

    return load_embeddings(backbone).data.weights_sha256


def _runs(experiment: str, filter_string: str):
    try:
        return mlflow.search_runs(experiment_names=[experiment], filter_string=filter_string)
    except mlflow.exceptions.MlflowException:
        return None


def classic_done(sha: str) -> bool:
    df = _runs("03-otimizacao-hiperparametros",
               f"tags.tipo = 'final' and tags.dados = 'reais' and params.backbone_weights_sha256 = '{sha}'")
    return df is not None and set(df.get("tags.tarefa", [])) >= {"idade", "menor18"}


def paper_done(shas: dict[str, str]) -> bool:
    """Um run-pai por configuração das 04–06, com os pesos e o max_epochs atuais."""
    for exp in ("04-multitarefa", "05-cabecas-13-16", "06-backbone-clip"):
        for name in EXPERIMENTS[exp]:
            cfg = CONFIGS[name]
            df = _runs(exp, f"tags.mlflow.runName = '{name}' and tags.dados = 'reais' and tags.protocolo = 'A'"
                            f" and params.max_epochs = '{cfg.max_epochs}'")
            if df is None or df.empty:
                return False
            # O run-pai não guarda o hash; ele está nos filhos (uma seed basta para conferir).
            child = _runs(exp, f"tags.mlflow.parentRunId = '{df.iloc[0]['run_id']}'"
                               f" and params.backbone_weights_sha256 = '{shas[cfg.backbone]}'")
            if child is None or child.empty:
                return False
    return True


def lopo_done(sha: str) -> bool:
    for name in ("m0", "F"):
        df = _runs(CONFIGS[name].experiment,
                   f"tags.mlflow.runName = '{name}-lopo' and tags.dados = 'reais' and tags.protocolo = 'B'"
                   f" and params.backbone_weights_sha256 = '{sha}' and params.max_epochs = '{CONFIGS[name].max_epochs}'")
        if df is None or df.empty:
            return False
    return True


def run_step(step: str, force: bool = False) -> str:
    workers = os.environ.get("LIMIAR_TRAIN_WORKERS", "2")
    if step == "classicos":
        if not force and classic_done(_weights_sha("farl-vit-b16")):
            return "pulado: experimentos 01–03 já estão no MLflow para estes embeddings"
        from limiar.classic.run import main as classic

        classic(["--experiment", "todos"])
    elif step == "paper":
        shas = {b: _weights_sha(b) for b in ("farl-vit-b16", "clip-vit-b16")}
        if not force and paper_done(shas):
            return "pulado: experimentos 04–06 já estão no MLflow para estes embeddings e épocas"
        from limiar.experiments.run import main as paper

        for exp in ("04-multitarefa", "05-cabecas-13-16", "06-backbone-clip"):
            paper(["--experiment", exp, "--workers", workers])
    elif step == "protocolo_b":
        if not force and lopo_done(_weights_sha("farl-vit-b16")):
            return "pulado: protocolo B já está no MLflow"
        from limiar.experiments.lopo import main as lopo

        lopo(["--runs", "m0,F", "--workers", workers])
    elif step == "registrar_promover":
        from limiar.pipeline.promote import promote

        d = promote(os.environ.get("LIMIAR_CHAMPION_CONFIG", "F"))
        return f"v{d.version}: {'promovido' if d.promoted else 'mantido'} ({d.reason})"
    elif step == "hipoteses":
        from limiar.experiments.hypotheses import main as hyp

        hyp([])
    else:
        raise ValueError(f"etapa desconhecida: {step}")
    return "executado"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--etapa", required=True, choices=STEPS)
    ap.add_argument("--forcar", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level="INFO", format="%(levelname)s %(name)s: %(message)s")
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    print(f"{args.etapa}: {run_step(args.etapa, args.forcar)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
