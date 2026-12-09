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
import multiprocessing
import os
import shutil
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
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
from limiar.models.multitask import MultiAgeNet, predict
from limiar.provenance import git_commit
from limiar.serving.pyfunc import build_metadata, log_pyfunc
from limiar.training.trainer import TORCH_NUM_THREADS, train

# Conjuntos avaliados em cada run: (prefixo no MLflow, split no EmbeddingSet)
EVAL_SPLITS = (("val", "val"), ("test", "test"), ("fgnet", "external_test"))


@dataclass
class SeedOutcome:
    run_id: str
    metrics: dict[str, float]


@dataclass
class SeedWork:
    """Resultado de treinar e avaliar uma seed, sem MLflow (pode rodar em outro processo)."""

    cfg: ExperimentConfig
    metrics: dict[str, float]
    thresholds: dict[int, float]
    state_dict: dict
    artifacts_dir: str  # pasta temporária com gráficos e JSONs; apagada depois do log


def eval_heads_for(cfg: ExperimentConfig) -> tuple[int, ...]:
    """O modelo só de idade é avaliado em todas as cabeças, para comparar com F e F6."""
    return cfg.heads or ALL_HEADS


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


def train_eval_seed(cfg: ExperimentConfig, data: EmbeddingSet) -> SeedWork:
    train_set, val_set = data.subset("train"), data.subset("val")
    heads = eval_heads_for(cfg)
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
        "train.best_val_error": result.best_val_error,
        "train.seconds": train_seconds,
    }
    tmp_path = Path(tempfile.mkdtemp(prefix=f"limiar-{cfg.name}-s{cfg.seed}-"))
    for prefix, split in EVAL_SPLITS:
        ds = data.subset(split)
        if len(ds) == 0:
            continue
        plot_dir = None if prefix == "val" else tmp_path / "graficos" / prefix
        metrics.update(evaluate_split(prefix, ds, result.model, heads, thresholds, age_rule, plot_dir))
    (tmp_path / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (tmp_path / "historico.json").write_text(json.dumps(result.history), encoding="utf-8")
    return SeedWork(cfg, metrics, thresholds, result.model.state_dict(), str(tmp_path))


def log_seed(work: SeedWork, data: EmbeddingSet) -> SeedOutcome:
    cfg, heads = work.cfg, eval_heads_for(work.cfg)
    with mlflow.start_run(run_name=f"{cfg.name}-s{cfg.seed}", nested=True) as run:
        mlflow.log_params(cfg.to_params())
        mlflow.log_params(
            {
                "backbone_weights_sha256": data.weights_sha256,
                "n_train": int((data.split == "train").sum()),
                "n_val": int((data.split == "val").sum()),
                "torch_num_threads": TORCH_NUM_THREADS,
                "git_commit": git_commit(),
            }
        )
        mlflow.log_artifacts(work.artifacts_dir)
        mlflow.log_metrics(work.metrics)
        net = MultiAgeNet.from_config(cfg, dim=data.dim)
        net.load_state_dict(work.state_dict)
        net.eval()
        metadata = build_metadata(
            cfg,
            embedding_dim=data.dim,
            weights_sha256=data.weights_sha256,
            operating_thresholds=work.thresholds,
            val_mae=work.metrics["val.age.mae"],
            val_f2={T: work.metrics[f"val.h{T}.f2_op"] for T in heads},
        )
        metadata["run_id"] = run.info.run_id
        log_pyfunc(net, metadata, input_example=data.subset("val").X[:2])
    shutil.rmtree(work.artifacts_dir, ignore_errors=True)
    return SeedOutcome(run.info.run_id, work.metrics)


# --- treino das seeds em paralelo: um processo por seed, 1 thread cada -------------------

_WORKER_DATA: EmbeddingSet | None = None


def _init_worker(data: EmbeddingSet) -> None:
    global _WORKER_DATA
    _WORKER_DATA = data


def _worker(cfg: ExperimentConfig) -> SeedWork:
    assert _WORKER_DATA is not None
    return train_eval_seed(cfg, _WORKER_DATA)


def default_workers(n_tasks: int) -> int:
    return max(1, min(n_tasks, (os.cpu_count() or 2) // 2))


def train_seeds(cfgs: list[ExperimentConfig], data: EmbeddingSet, workers: int) -> list[SeedWork]:
    """Mesmo resultado em série ou em paralelo: cada seed é determinística e usa 1 thread."""
    if workers <= 1 or len(cfgs) <= 1:
        return [train_eval_seed(c, data) for c in cfgs]
    ctx = multiprocessing.get_context("spawn")  # sem fork: o PyTorch/OpenMP do pai não vaza
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx,
                             initializer=_init_worker, initargs=(data,)) as ex:
        return list(ex.map(_worker, cfgs))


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
    cfg: ExperimentConfig, data: EmbeddingSet, seeds: tuple[int, ...], synthetic: bool,
    workers: int | None = None, works: list[SeedWork] | None = None,
) -> list[SeedOutcome]:
    """Treina as seeds (ou usa `works` já treinados) e registra tudo no MLflow."""
    if works is None:
        works = train_seeds([cfg.with_seed(s) for s in seeds], data, workers or default_workers(len(seeds)))
    mlflow.set_experiment(cfg.experiment)
    with mlflow.start_run(run_name=cfg.name):
        mlflow.log_params({k: v for k, v in cfg.to_params().items() if k != "seed"})
        mlflow.set_tags({"protocolo": "A", "dados": "sinteticos" if synthetic else "reais"})
        mlflow.log_param("seeds", ",".join(map(str, seeds)))
        outcomes = [log_seed(w, data) for w in works]
        mlflow.log_metrics(aggregate(outcomes))
        mlflow.set_tag("child_run_ids", ",".join(o.run_id for o in outcomes))
    return outcomes


def load_data(backbone: str, synthetic: bool, synthetic_n: int) -> EmbeddingSet:
    if synthetic:
        seed = 0 if backbone == "farl-vit-b16" else 1
        return make_synthetic(n=synthetic_n, seed=seed, n_external=max(200, synthetic_n // 6), backbone=backbone)
    from limiar.data.embeddings import load_embeddings  # import tardio: só quem usa dados reais precisa do banco

    return load_embeddings(backbone).data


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
    ap.add_argument("--workers", type=int, default=None,
                    help="processos de treino em paralelo (padrão: metade dos núcleos)")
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

    # Treina todas as (configuração, seed) do mesmo backbone num único pool de processos,
    # e depois registra no MLflow, configuração por configuração, no processo principal.
    cache: dict[str, EmbeddingSet] = {}
    for name in names:
        if CONFIGS[name].backbone not in cache:
            cache[CONFIGS[name].backbone] = load_data(CONFIGS[name].backbone, args.synthetic, args.synthetic_n)
    works: dict[str, list[SeedWork]] = {}
    for backbone, data in cache.items():
        cfgs = [CONFIGS[n].with_seed(s) for n in names if CONFIGS[n].backbone == backbone for s in seeds]
        t0 = time.perf_counter()
        done = train_seeds(cfgs, data, args.workers or default_workers(len(cfgs)))
        print(f"{backbone}: {len(cfgs)} treinos em {time.perf_counter() - t0:.0f} s")
        for w in done:
            works.setdefault(w.cfg.name, []).append(w)
    for name in names:
        cfg = CONFIGS[name]
        outcomes = run_config(cfg, cache[cfg.backbone], seeds, args.synthetic, works=works[name])
        f2 = [o.metrics.get("test.h18.f2_op", math.nan) for o in outcomes]
        mae = [o.metrics["test.age.mae"] for o in outcomes]
        print(f"{name}: MAE teste {np.mean(mae):.2f} | F2@18 teste {np.nanmean(f2):.3f} ({len(seeds)} seeds)")


if __name__ == "__main__":
    main()
