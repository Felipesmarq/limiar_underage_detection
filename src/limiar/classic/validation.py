"""Protocolos de validação da spec 003: holdout (R3), k-fold (R4), LOPO no FG-NET (R5) e teste externo (R6).

Regra comum (Art. 4; ADR 0006): o limiar de operação da `menor18` é escolhido num conjunto
de calibração disjunto do conjunto avaliado. Toda função confere essa disjunção.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from limiar import SEED
from limiar.classic.models import MINOR_THRESHOLD, build_pipeline
from limiar.data.dataset import EmbeddingSet
from limiar.evaluation.metrics import age_metrics, decision_metrics, head_metrics
from limiar.evaluation.operating_point import decide, threshold_for_recall

N_FOLDS = 5
# Com 12 threads (CPU de notebook com núcleos P e E), o OpenBLAS fica ~15x mais lento em
# matrizes pequenas: um PCA de 420×512 vai de 16 ms para 285 ms. 4 threads é o ponto bom.
BLAS_THREADS = 4
LOPO_CALIBRATION_PEOPLE = 8

PRIMARY = {"idade": "mae", "menor18": "f2_op"}
SUPPORT = {"idade": "rmse", "menor18": "pr_auc"}
GREATER_IS_BETTER = {"idade": False, "menor18": True}


class LeakageError(AssertionError):
    pass


def assert_disjoint(a: np.ndarray, b: np.ndarray, what: str) -> None:
    common = set(np.asarray(a).tolist()) & set(np.asarray(b).tolist())
    if common:
        raise LeakageError(f"{what}: {len(common)} itens em comum, ex.: {sorted(common)[:3]}")


def _target(task: str, age: np.ndarray) -> np.ndarray:
    return age.astype(float) if task == "idade" else (age < MINOR_THRESHOLD).astype(int)


def fit(task: str, family: str, params: dict[str, Any] | None, ds: EmbeddingSet) -> Pipeline:
    pipe = build_pipeline(task, family, params)
    with threadpool_limits(limits=BLAS_THREADS, user_api="blas"):
        pipe.fit(ds.X, _target(task, ds.age))
    return pipe


def scores(task: str, pipe: Pipeline, X: np.ndarray) -> np.ndarray:
    """Idade predita (regressão) ou P(menor de 18) (classificação)."""
    with threadpool_limits(limits=BLAS_THREADS, user_api="blas"):
        if task == "idade":
            return pipe.predict(X).astype(float)
        return pipe.predict_proba(X)[:, list(pipe.classes_).index(1)].astype(float)


def evaluate(task: str, pipe: Pipeline, ds: EmbeddingSet, threshold: float | None) -> dict[str, float]:
    s = scores(task, pipe, ds.X)
    if task == "idade":
        return age_metrics(ds.age, s)
    return head_metrics(ds.age, MINOR_THRESHOLD, s, threshold)


def calibrate(task: str, pipe: Pipeline, calib: EmbeddingSet) -> float | None:
    if task == "idade":
        return None
    return threshold_for_recall(scores(task, pipe, calib.X), calib.age < MINOR_THRESHOLD)


@dataclass
class FoldResult:
    fold: int
    metrics: dict[str, float]
    fit_seconds: float


@dataclass
class CVResult:
    task: str
    family: str
    params: dict[str, Any]
    folds: list[FoldResult] = field(default_factory=list)
    models: list[Pipeline] = field(default_factory=list)  # só com keep_models=True

    def values(self, metric: str) -> np.ndarray:
        return np.array([f.metrics[metric] for f in self.folds], dtype=float)

    def mean(self, metric: str) -> float:
        return float(np.nanmean(self.values(metric)))

    def std(self, metric: str) -> float:
        v = self.values(metric)
        return float(np.nanstd(v, ddof=1)) if len(v) > 1 else 0.0

    @property
    def primary(self) -> float:
        return self.mean(PRIMARY[self.task])

    @property
    def support(self) -> float:
        return self.mean(SUPPORT[self.task])

    def summary(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for k in self.folds[0].metrics:
            out[f"cv.{k}.mean"] = self.mean(k)
            out[f"cv.{k}.std"] = self.std(k)
        for f in self.folds:
            for k in (PRIMARY[self.task], SUPPORT[self.task]):
                out[f"fold{f.fold}.{k}"] = f.metrics[k]
        out["cv.fit_seconds.mean"] = float(np.mean([f.fit_seconds for f in self.folds]))
        return out


def kfold(
    task: str, family: str, params: dict[str, Any] | None, data: EmbeddingSet, keep_models: bool = False
) -> CVResult:
    """R4: 5 folds do `train` (spec 001); limiar calibrado no `val`, que não está em fold nenhum."""
    train, val = data.subset("train"), data.subset("val")
    assert_disjoint(train.sample_id, val.sample_id, "treino × calibração")
    result = CVResult(task, family, dict(params or {}))
    for k in range(N_FOLDS):
        tr, ev = train.take(train.fold != k), train.take(train.fold == k)
        if len(ev) == 0:
            raise ValueError(f"fold {k} vazio")
        assert_disjoint(tr.sample_id, ev.sample_id, f"fold {k}: treino × avaliação")
        t0 = time.perf_counter()
        pipe = fit(task, family, params, tr)
        fit_s = time.perf_counter() - t0
        threshold = calibrate(task, pipe, val)
        result.folds.append(FoldResult(k, evaluate(task, pipe, ev, threshold), fit_s))
        if keep_models:
            result.models.append(pipe)
    return result


@dataclass
class HoldoutResult:
    pipe: Pipeline
    threshold: float | None
    metrics: dict[str, dict[str, float]]  # split avaliado -> métricas
    fit_seconds: float


def holdout(
    task: str, family: str, params: dict[str, Any] | None, data: EmbeddingSet,
    eval_splits: tuple[str, ...] = ("test",),
) -> HoldoutResult:
    """R3 e R6: treino no `train` inteiro, limiar no `val`, avaliação nos splits pedidos."""
    train, val = data.subset("train"), data.subset("val")
    t0 = time.perf_counter()
    pipe = fit(task, family, params, train)
    fit_s = time.perf_counter() - t0
    threshold = calibrate(task, pipe, val)
    metrics = {}
    for split in eval_splits:
        ds = data.subset(split)
        if len(ds) == 0:
            continue
        assert_disjoint(np.concatenate([train.sample_id, val.sample_id]), ds.sample_id, f"treino/calibração × {split}")
        metrics[split] = evaluate(task, pipe, ds, threshold)
    return HoldoutResult(pipe, threshold, metrics, fit_s)


@dataclass
class LopoResult:
    metrics: dict[str, float]
    n_people: int
    calibration_fallbacks: int  # rodadas sem positivos na calibração (limiar veio do treino)
    seconds: float


def lopo(
    task: str, family: str, params: dict[str, Any] | None, data: EmbeddingSet,
    n_calibration: int = LOPO_CALIBRATION_PEOPLE,
) -> LopoResult:
    """R5: Leave-One-Person-Out no FG-NET, hiperparâmetros fixos (ADR 0008)."""
    fg = data.subset("external_test")
    if len(fg) == 0:
        raise ValueError("sem amostras do FG-NET (split external_test) para o LOPO")
    if fg.subject_id is None or (fg.subject_id == "").any():
        raise ValueError("FG-NET sem subject_id: o LOPO precisa da pessoa de cada foto")
    people = np.array(sorted(set(fg.subject_id.tolist())))
    all_scores = np.empty(len(fg))
    all_decisions = np.zeros(len(fg), dtype=bool)
    evaluated = np.zeros(len(fg), dtype=int)
    fallbacks = 0
    t0 = time.perf_counter()
    for i, person in enumerate(people):
        rest = people[people != person]
        calib_people = np.random.default_rng(SEED + i).choice(rest, size=min(n_calibration, len(rest) - 1), replace=False)
        test_m = fg.subject_id == person
        calib_m = np.isin(fg.subject_id, calib_people)
        train_m = ~test_m & ~calib_m
        assert_disjoint(fg.subject_id[train_m], fg.subject_id[test_m], f"LOPO {person}: treino × teste")
        assert_disjoint(fg.subject_id[calib_m], fg.subject_id[test_m], f"LOPO {person}: calibração × teste")
        tr, cal, te = fg.take(train_m), fg.take(calib_m), fg.take(test_m)
        pipe = fit(task, family, params, tr)
        s = scores(task, pipe, te.X)
        all_scores[test_m] = s
        evaluated[test_m] += 1
        if task == "menor18":
            if (cal.age < MINOR_THRESHOLD).any():
                thr = calibrate(task, pipe, cal)
            else:
                fallbacks += 1
                thr = calibrate(task, pipe, tr)
            all_decisions[test_m] = decide(s, thr)
    if not (evaluated == 1).all():
        raise LeakageError("LOPO: alguma foto não foi avaliada exatamente uma vez")

    if task == "idade":
        metrics = age_metrics(fg.age, all_scores)
    else:
        y = fg.age < MINOR_THRESHOLD
        metrics = {f"{k}_op": v for k, v in decision_metrics(y, all_decisions).items()}
        from sklearn.metrics import average_precision_score

        metrics["pr_auc"] = float(average_precision_score(y, all_scores)) if 0 < y.sum() < len(y) else float("nan")
        metrics["n_pos"], metrics["n_neg"] = float(y.sum()), float((~y).sum())
    return LopoResult(metrics, len(people), fallbacks, time.perf_counter() - t0)
