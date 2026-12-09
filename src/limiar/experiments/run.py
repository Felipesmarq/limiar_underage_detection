"""Roda os experimentos da spec 004 (tabela R13) e registra tudo no MLflow.

Uso:
    python -m limiar.experiments.run --experiment 04-multitarefa [--runs F,m0] [--seeds 42-46]
    python -m limiar.experiments.run --experiment 04-multitarefa --synthetic   # sem datasets

Cada configuração vira um run-pai com média e desvio-padrão das seeds; cada seed é um
run-filho com métricas (R11), gráficos (R12) e o modelo pyfunc (R17).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import mlflow
import numpy as np

from limiar.config import ALL_HEADS, CONFIGS, EXPERIMENTS, SEEDS, ExperimentConfig
from limiar.data.dataset import EmbeddingSet
from limiar.data.synthetic import make_synthetic
from limiar.evaluation import plots
from limiar.evaluation.metrics import age_metrics, head_metrics
from limiar.evaluation.operating_point import age_rule_score, threshold_for_recall
from limiar.models.multitask import predict
from limiar.serving.pyfunc import build_metadata, log_pyfunc
from limiar.training.trainer import TORCH_NUM_THREADS, train

# Conjuntos avaliados em cada run: (prefixo no MLflow, split no EmbeddingSet)
EVAL_SPLITS = (("val", "val"), ("test", "test"), ("fgnet", "external_test"))


@dataclass
class SeedOutcome:
    run_id: str
    metrics: dict[str, float]


def eval_heads_for(cfg: ExperimentConfig) -> tuple[int, ...]:
    """O modelo só de idade é avaliado em todas as cabeças, para comparar com F e F6."""
    return cfg.heads or ALL_HEADS


def git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "desconhecido"


def evaluate_split(
    prefix: str,
    ds: EmbeddingSet,
    net,
    heads: tuple[int, ...],
    thresholds: dict[int, float],
    age_rule_thresholds: dict[int, float] | None,
    plot_dir: Path | None,
) -> dict[str, float]:
    p = predict(net, ds.X, heads)
    out = {f"{prefix}.age.{k}": v for k, v in age_metrics(ds.age, p.predicted_age).items()}
    for T in heads:
        for k, v in head_metrics(ds.age, T, p.minor_prob[T], thresholds[T]).items():
            out[f"{prefix}.h{T}.{k}"] = v
        if age_rule_thresholds is not None:  # decisão principal do baseline (R9)
            score = age_rule_score(p.predicted_age)
            for k, v in head_metrics(ds.age, T, score, age_rule_thresholds[T]).items():
                out[f"{prefix}.h{T}_regra_idade.{k}"] = v
    if plot_dir is not None:
        plot_dir.mkdir(parents=True, exist_ok=True)
        for T in heads:
            plots.confusion_matrix_plot(ds.age, T, p.minor_prob[T], thresholds[T], plot_dir / f"confusao_h{T}.png")
        plots.pr_curves_plot(ds.age, p.minor_prob, plot_dir / "curvas_pr.png")
        plots.residuals_plot(ds.age, p.predicted_age, plot_dir / "residuos_idade.png")
    return out


def run_seed(cfg: ExperimentConfig, data: EmbeddingSet) -> SeedOutcome:
    train_set, val_set = data.subset("train"), data.subset("val")
    heads = eval_heads_for(cfg)
    with mlflow.start_run(run_name=f"{cfg.name}-s{cfg.seed}", nested=True) as run:
        mlflow.log_params(cfg.to_params())
        mlflow.log_params(
            {
                "backbone_weights_sha256": data.weights_sha256,
                "n_train": len(train_set),
                "n_val": len(val_set),
                "torch_num_threads": TORCH_NUM_THREADS,
                "git_commit": git_commit(),
            }
        )
        t0 = time.perf_counter()
        result = train(cfg, train_set, val_set)
        train_seconds = time.perf_counter() - t0

        pv = predict(result.model, val_set.X, heads)
        thresholds = {T: threshold_for_recall(pv.minor_prob[T], val_set.age < T) for T in heads}
        age_rule = None
        if cfg.age_only:
            score = age_rule_score(pv.predicted_age)
            age_rule = {T: threshold_for_recall(score, val_set.age < T) for T in heads}

        metrics: dict[str, float] = {
            "train.best_epoch": result.best_epoch,
            "train.epochs_run": result.epochs_run,
            "train.best_val_loss": result.best_val_loss,
            "train.seconds": train_seconds,
        }
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            for prefix, split in EVAL_SPLITS:
                ds = data.subset(split)
                if len(ds) == 0:
                    continue
                plot_dir = None if prefix == "val" else tmp_path / "graficos" / prefix
                metrics.update(
                    evaluate_split(prefix, ds, result.model, heads, thresholds, age_rule, plot_dir)
                )
            (tmp_path / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
            (tmp_path / "historico.json").write_text(json.dumps(result.history), encoding="utf-8")
            mlflow.log_artifacts(str(tmp_path))
        mlflow.log_metrics(metrics)

        metadata = build_metadata(
            cfg,
            embedding_dim=data.dim,
            weights_sha256=data.weights_sha256,
            operating_thresholds=thresholds,
            val_mae=metrics["val.age.mae"],
            val_f2={T: metrics[f"val.h{T}.f2_op"] for T in heads},
        )
        metadata["run_id"] = run.info.run_id
        log_pyfunc(result.model, metadata, input_example=val_set.X[:2])
        return SeedOutcome(run.info.run_id, metrics)


def aggregate(outcomes: list[SeedOutcome]) -> dict[str, float]:
    keys = set.intersection(*(set(o.metrics) for o in outcomes))
    agg: dict[str, float] = {}
    for k in sorted(keys):
        vals = np.array([o.metrics[k] for o in outcomes], dtype=float)
        vals = vals[~np.isnan(vals)]
        if len(vals) == 0:
            continue
        agg[f"{k}.mean"] = float(vals.mean())
        agg[f"{k}.std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
    return agg


def run_config(
    cfg: ExperimentConfig, data: EmbeddingSet, seeds: tuple[int, ...], synthetic: bool
) -> list[SeedOutcome]:
    mlflow.set_experiment(cfg.experiment)
    with mlflow.start_run(run_name=cfg.name):
        mlflow.log_params({k: v for k, v in cfg.to_params().items() if k != "seed"})
        mlflow.set_tags({"protocolo": "A", "dados": "sinteticos" if synthetic else "reais"})
        mlflow.log_param("seeds", ",".join(map(str, seeds)))
        outcomes = [run_seed(cfg.with_seed(s), data) for s in seeds]
        mlflow.log_metrics(aggregate(outcomes))
        mlflow.set_tag("child_run_ids", ",".join(o.run_id for o in outcomes))
    return outcomes


def load_data(backbone: str, synthetic: bool, synthetic_n: int) -> EmbeddingSet:
    if synthetic:
        seed = 0 if backbone == "farl-vit-b16" else 1
        return make_synthetic(n=synthetic_n, seed=seed, n_external=max(200, synthetic_n // 6), backbone=backbone)
    raise NotImplementedError(
        "Os embeddings reais chegam com a tarefa T11 da spec 004 (depende das specs 001 e 002). "
        "Use --synthetic por enquanto."
    )


def parse_seeds(text: str) -> tuple[int, ...]:
    if "-" in text:
        lo, hi = map(int, text.split("-"))
        return tuple(range(lo, hi + 1))
    return tuple(int(s) for s in text.split(","))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiment", required=True, choices=sorted(EXPERIMENTS))
    ap.add_argument("--runs", help="subconjunto de configurações, separadas por vírgula")
    ap.add_argument("--seeds", default=f"{SEEDS[0]}-{SEEDS[-1]}")
    ap.add_argument("--synthetic", action="store_true", help="usa embeddings sintéticos")
    ap.add_argument("--synthetic-n", type=int, default=6000)
    ap.add_argument(
        "--tracking-uri",
        default=os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000"),
    )
    args = ap.parse_args(argv)

    names = EXPERIMENTS[args.experiment]
    if args.runs:
        wanted = tuple(r.strip() for r in args.runs.split(","))
        unknown = set(wanted) - set(names)
        if unknown:
            ap.error(f"configurações fora do experimento {args.experiment}: {sorted(unknown)}")
        names = wanted
    seeds = parse_seeds(args.seeds)
    mlflow.set_tracking_uri(args.tracking_uri)

    cache: dict[str, EmbeddingSet] = {}
    for name in names:
        cfg = CONFIGS[name]
        if cfg.backbone not in cache:
            cache[cfg.backbone] = load_data(cfg.backbone, args.synthetic, args.synthetic_n)
        outcomes = run_config(cfg, cache[cfg.backbone], seeds, args.synthetic)
        f2 = [o.metrics.get("test.h18.f2_op", math.nan) for o in outcomes]
        mae = [o.metrics["test.age.mae"] for o in outcomes]
        print(f"{name}: MAE teste {np.mean(mae):.2f} | F2@18 teste {np.nanmean(f2):.3f} ({len(seeds)} seeds)")


if __name__ == "__main__":
    main()
