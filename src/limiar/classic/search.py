"""Otimização de hiperparâmetros (spec 003, R10): Optuna (TPE) e Grid Search no KNN.

As duas estratégias avaliam cada configuração pelo mesmo k-fold (R4) e chamam `on_eval`
a cada avaliação, para o chamador registrar no MLflow.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

import optuna

from limiar import SEED
from limiar.classic.models import KNN_GRID, default_trial_params, suggest
from limiar.classic.validation import GREATER_IS_BETTER, PRIMARY, CVResult, kfold
from limiar.data.dataset import EmbeddingSet

OnEval = Callable[[int, dict[str, Any], CVResult], None]


@dataclass
class SearchResult:
    strategy: str  # optuna | grid
    task: str
    family: str
    best_params: dict[str, Any]
    best_value: float
    n_evaluations: int
    seconds: float
    history: list[tuple[dict[str, Any], float]] = field(default_factory=list)


def optuna_search(
    task: str, family: str, data: EmbeddingSet, n_trials: int = 30, timeout_s: float | None = 45 * 60,
    on_eval: OnEval | None = None, seed: int = SEED,
) -> SearchResult:
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    direction = "maximize" if GREATER_IS_BETTER[task] else "minimize"
    study = optuna.create_study(direction=direction, sampler=optuna.samplers.TPESampler(seed=seed))
    study.enqueue_trial(default_trial_params(task, family))  # começa pelos padrões do plan §2
    history: list[tuple[dict[str, Any], float]] = []

    def objective(trial: optuna.Trial) -> float:
        params = suggest(trial, task, family)
        trial.set_user_attr("params", params)
        cv = kfold(task, family, params, data)
        value = cv.primary
        history.append((params, value))
        if on_eval:
            on_eval(trial.number, params, cv)
        return value

    t0 = time.perf_counter()
    study.optimize(objective, n_trials=n_trials, timeout=timeout_s, catch=(ValueError, MemoryError, ArithmeticError))
    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not completed:
        raise RuntimeError(f"Optuna: nenhuma tentativa concluída para {family}/{task}")
    best = study.best_trial
    best_params = dict(best.user_attrs["params"])
    return SearchResult("optuna", task, family, best_params, float(best.value), len(completed),
                        time.perf_counter() - t0, history)


def grid_search_knn(task: str, data: EmbeddingSet, on_eval: OnEval | None = None) -> SearchResult:
    better = (lambda a, b: a > b) if GREATER_IS_BETTER[task] else (lambda a, b: a < b)
    best_params, best_value = None, None
    history: list[tuple[dict[str, Any], float]] = []
    t0 = time.perf_counter()
    for i, params in enumerate(KNN_GRID):
        cv = kfold(task, "knn", params, data)
        history.append((params, cv.primary))
        if on_eval:
            on_eval(i, params, cv)
        if best_value is None or better(cv.primary, best_value):
            best_params, best_value = dict(params), cv.primary
    return SearchResult("grid", task, "knn", best_params, float(best_value), len(KNN_GRID),
                        time.perf_counter() - t0, history)


def best_of(results: list[SearchResult]) -> SearchResult:
    task = results[0].task
    key = (lambda r: -r.best_value) if GREATER_IS_BETTER[task] else (lambda r: r.best_value)
    return sorted(results, key=lambda r: (key(r), r.family, r.strategy))[0]


__all__ = ["SearchResult", "optuna_search", "grid_search_knn", "best_of", "PRIMARY"]
