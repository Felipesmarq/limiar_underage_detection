"""Experimentos 01, 02 e 03 da spec 003, registrados no MLflow (Art. 6).

Uso:
    python -m limiar.classic.run --experiment 01-baseline
    python -m limiar.classic.run --experiment 02-comparacao-modelos
    python -m limiar.classic.run --experiment 03-otimizacao-hiperparametros [--n-trials 30] [--timeout-min 45]
    python -m limiar.classic.run --experiment todos --synthetic        # sem datasets
    python -m limiar.classic.run --experiment relatorio                # só a tabela do R11
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn

import limiar
from limiar.classic.models import BASELINE, FAMILIES, MINOR_THRESHOLD, TASKS
from limiar.classic.report import write_report
from limiar.classic.search import SearchResult, best_of, grid_search_knn, optuna_search
from limiar.classic.selection import Candidate, select_for_optimization
from limiar.classic.validation import CVResult, HoldoutResult, holdout, kfold, lopo, scores
from limiar.data.dataset import EmbeddingSet
from limiar.data.synthetic import make_synthetic
from limiar.evaluation import plots
from limiar.provenance import git_commit
from limiar.settings import REPO_ROOT

EXP01, EXP02, EXP03 = "01-baseline", "02-comparacao-modelos", "03-otimizacao-hiperparametros"
SPLIT_PREFIX = {"test": "test", "external_test": "fgnet"}


@dataclass
class Context:
    data: EmbeddingSet
    synthetic: bool

    @property
    def tags(self) -> dict[str, str]:
        return {"spec": "003", "dados": "sinteticos" if self.synthetic else "reais"}

    def base_params(self) -> dict[str, Any]:
        return {
            "backbone": self.data.backbone,
            "backbone_weights_sha256": self.data.weights_sha256,
            "n_train": int((self.data.split == "train").sum()),
            "n_val": int((self.data.split == "val").sum()),
            "git_commit": git_commit(),
        }


def _params(task: str, family: str, params: dict[str, Any]) -> dict[str, Any]:
    return {"tarefa": task, "familia": family, **{f"hp.{k}": v for k, v in params.items()}}


def _log_cv(ctx: Context, cv: CVResult, origem: str) -> None:
    mlflow.set_tags({**ctx.tags, "tipo": "avaliacao", "origem": origem, "tarefa": cv.task, "familia": cv.family})
    mlflow.log_params({**ctx.base_params(), **_params(cv.task, cv.family, cv.params)})
    mlflow.log_metrics(cv.summary())


def _log_holdout(ctx: Context, task: str, ho: HoldoutResult, extra_metrics: dict[str, float] | None = None) -> None:
    metrics: dict[str, float] = {"holdout.fit_seconds": ho.fit_seconds}
    if ho.threshold is not None:
        metrics["holdout.operating_threshold"] = ho.threshold
    for split, m in ho.metrics.items():
        metrics.update({f"{SPLIT_PREFIX.get(split, split)}.{k}": v for k, v in m.items()})
    metrics.update(extra_metrics or {})
    mlflow.log_metrics(metrics)
    with tempfile.TemporaryDirectory() as tmp:
        for split in ho.metrics:
            ds = ctx.data.subset(split)
            s = scores(task, ho.pipe, ds.X)
            d = Path(tmp) / "graficos" / SPLIT_PREFIX.get(split, split)
            d.mkdir(parents=True, exist_ok=True)
            if task == "idade":
                plots.residuals_plot(ds.age, s, d / "residuos_idade.png")
            else:
                plots.confusion_matrix_plot(ds.age, MINOR_THRESHOLD, s, ho.threshold, d / "confusao_h18.png")
                plots.pr_curves_plot(ds.age, {MINOR_THRESHOLD: s}, d / "curva_pr.png")
        (Path(tmp) / "metricas.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        mlflow.log_artifacts(tmp)
    mlflow.sklearn.log_model(
        ho.pipe,
        name="model",
        skops_trusted_types=trusted_types(ho.pipe),
        code_paths=[str(Path(limiar.__file__).parent)],
    )


TRUSTED_PREFIXES = ("sklearn.", "numpy.", "limiar.")


def trusted_types(pipe) -> list[str]:
    """Tipos que o skops (serializador do MLflow 3.18) pede para declarar como confiáveis.

    Só aceita tipos do scikit-learn, do NumPy e do próprio pacote (por exemplo, o
    `AdamOptimizer` do MLP e o `ClampedPCA`). Qualquer outro tipo é erro.
    """
    import skops.io as sio

    untrusted = sio.get_untrusted_types(data=sio.dumps(pipe))
    foreign = [t for t in untrusted if not t.startswith(TRUSTED_PREFIXES)]
    if foreign:
        raise TypeError(f"tipos fora do scikit-learn/NumPy/limiar no modelo: {foreign}")
    return list(untrusted)


def exp01_baseline(ctx: Context) -> None:
    mlflow.set_experiment(EXP01)
    for task in TASKS:
        with mlflow.start_run(run_name=f"{BASELINE}-{task}"):
            cv = kfold(task, BASELINE, None, ctx.data)
            _log_cv(ctx, cv, "baseline")
            _log_holdout(ctx, task, holdout(task, BASELINE, None, ctx.data, ("test",)))


def exp02_comparison(ctx: Context, families: tuple[str, ...] = FAMILIES) -> dict[str, list[str]]:
    mlflow.set_experiment(EXP02)
    selection: dict[str, list[str]] = {}
    for task in TASKS:
        candidates = []
        for family in families:
            with mlflow.start_run(run_name=f"{family}-{task}"):
                cv = kfold(task, family, None, ctx.data)
                _log_cv(ctx, cv, "padrao")
            candidates.append(Candidate(family, cv.primary, cv.support))
        selection[task] = select_for_optimization(task, candidates)
    with mlflow.start_run(run_name="selecao"):
        mlflow.set_tags({**ctx.tags, "tipo": "selecao"})
        mlflow.log_params({f"selecao.{t}": ",".join(f) for t, f in selection.items()})
        mlflow.log_dict(selection, "selecao.json")
    return selection


def read_selection(ctx: Context) -> dict[str, list[str]]:
    runs = mlflow.search_runs(
        experiment_names=[EXP02],
        filter_string=f"tags.tipo = 'selecao' and tags.dados = '{ctx.tags['dados']}'",
        order_by=["attributes.start_time DESC"],
        max_results=1,
    )
    if runs.empty:
        raise SystemExit(f"rode antes: python -m limiar.classic.run --experiment {EXP02}")
    return {t: runs.iloc[0][f"params.selecao.{t}"].split(",") for t in TASKS}


def _logged_search(ctx: Context, run_name: str, task: str, family: str, strategy: str, search_fn) -> SearchResult:
    with mlflow.start_run(run_name=run_name):
        mlflow.set_tags({**ctx.tags, "tipo": "busca", "estrategia": strategy, "tarefa": task, "familia": family})
        mlflow.log_params({**ctx.base_params(), "tarefa": task, "familia": family, "estrategia": strategy})

        def on_eval(i: int, params: dict[str, Any], cv: CVResult) -> None:
            with mlflow.start_run(run_name=f"{strategy}-{i:03d}", nested=True):
                _log_cv(ctx, cv, strategy)

        result: SearchResult = search_fn(on_eval)
        mlflow.log_params({f"melhor.{k}": v for k, v in result.best_params.items()})
        mlflow.log_metrics({"melhor_valor": result.best_value, "avaliacoes": result.n_evaluations,
                            "segundos": result.seconds})
    return result


def exp03_optimization(ctx: Context, n_trials: int, timeout_min: float) -> dict[str, SearchResult]:
    selection = read_selection(ctx)
    mlflow.set_experiment(EXP03)
    finals: dict[str, SearchResult] = {}
    for task in TASKS:
        results = [
            _logged_search(
                ctx, f"optuna-{family}-{task}", task, family, "optuna",
                lambda cb, f=family: optuna_search(task, f, ctx.data, n_trials, timeout_min * 60, on_eval=cb),
            )
            for family in selection[task]
        ]
        results.append(
            _logged_search(ctx, f"grid-knn-{task}", task, "knn", "grid",
                           lambda cb: grid_search_knn(task, ctx.data, on_eval=cb))
        )
        best = best_of(results)
        finals[task] = best
        with mlflow.start_run(run_name=f"final-{task}"):
            mlflow.set_tags({**ctx.tags, "tipo": "final", "tarefa": task, "familia": best.family,
                             "estrategia": best.strategy})
            mlflow.log_params({**ctx.base_params(), **_params(task, best.family, best.best_params)})
            mlflow.log_metric(f"cv.{'mae' if task == 'idade' else 'f2_op'}.mean", best.best_value)
            ho = holdout(task, best.family, best.best_params, ctx.data, ("test", "external_test"))
            lp = lopo(task, best.family, best.best_params, ctx.data)
            extra = {f"lopo.{k}": v for k, v in lp.metrics.items()}
            extra.update({"lopo.pessoas": lp.n_people, "lopo.calibracao_fallback": lp.calibration_fallbacks,
                          "lopo.segundos": lp.seconds})
            _log_holdout(ctx, task, ho, extra)
    return finals


def load_data(synthetic: bool, n: int, subjects: int) -> EmbeddingSet:
    if synthetic:
        return make_synthetic(n=n, seed=0, n_external=max(200, n // 6), n_subjects=subjects)
    from limiar.data.embeddings import load_embeddings

    return load_embeddings("farl-vit-b16").data


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiment", required=True, choices=[EXP01, EXP02, EXP03, "todos", "relatorio"])
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--synthetic-n", type=int, default=3000)
    ap.add_argument("--synthetic-subjects", type=int, default=82, help=argparse.SUPPRESS)
    ap.add_argument("--families", default=",".join(FAMILIES), help=argparse.SUPPRESS)
    ap.add_argument("--n-trials", type=int, default=30)
    ap.add_argument("--timeout-min", type=float, default=45)
    ap.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    ap.add_argument("--report", type=Path, default=REPO_ROOT / "reports" / "tabelas" / "comparacao_003.md")
    args = ap.parse_args(argv)
    mlflow.set_tracking_uri(args.tracking_uri)
    dados = "sinteticos" if args.synthetic else "reais"

    if args.experiment != "relatorio":
        ctx = Context(load_data(args.synthetic, args.synthetic_n, args.synthetic_subjects), args.synthetic)
        if args.experiment in (EXP01, "todos"):
            exp01_baseline(ctx)
        if args.experiment in (EXP02, "todos"):
            print("selecionados para otimização:", exp02_comparison(ctx, tuple(args.families.split(","))))
        if args.experiment in (EXP03, "todos"):
            for task, r in exp03_optimization(ctx, args.n_trials, args.timeout_min).items():
                print(f"final {task}: {r.family} ({r.strategy}) = {r.best_value:.4f}")
    print("tabela:", write_report(args.report, dados))


if __name__ == "__main__":
    main()
