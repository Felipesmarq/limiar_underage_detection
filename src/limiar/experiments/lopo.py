"""Protocolo B da spec 004 (R14; ADR 0008): Leave-One-Person-Out no FG-NET para m0 e F.

Hiperparâmetros fixos (os da tabela R13), seed 42. Em cada rodada: 1 pessoa no teste,
8 das 81 restantes na validação (early stopping e limiar t*) e o resto no treino.
As predições das 82 rodadas são juntadas e avaliadas uma vez.

Uso:
    python -m limiar.experiments.lopo [--runs m0,F] [--synthetic]
"""

from __future__ import annotations

import argparse
import os
import time
from dataclasses import dataclass

import mlflow
import numpy as np
from sklearn.metrics import average_precision_score

from limiar import SEED
from limiar.config import CONFIGS, PAPER_HEADS, ExperimentConfig
from limiar.data.dataset import EmbeddingSet
from limiar.evaluation.metrics import age_metrics, decision_metrics
from limiar.evaluation.operating_point import age_rule_score, decide, threshold_for_recall
from limiar.models.multitask import predict
from limiar.provenance import git_commit
from limiar.training.trainer import train

CALIBRATION_PEOPLE = 8
DEFAULT_RUNS = ("m0", "F")


class LeakageError(AssertionError):
    pass


@dataclass
class LopoOutcome:
    metrics: dict[str, float]
    n_people: int
    fallbacks: int
    seconds: float


def _threshold(scores, ages, T, fallback_scores, fallback_ages) -> tuple[float, bool]:
    if (ages < T).any():
        return threshold_for_recall(scores, ages < T), False
    return threshold_for_recall(fallback_scores, fallback_ages < T), True


def run_lopo(cfg: ExperimentConfig, data: EmbeddingSet, n_calibration: int = CALIBRATION_PEOPLE) -> LopoOutcome:
    fg = data.subset("external_test")
    if len(fg) == 0 or fg.subject_id is None or (fg.subject_id == "").any():
        raise ValueError("o protocolo B precisa do FG-NET (split external_test) com subject_id")
    heads = cfg.heads or PAPER_HEADS
    people = np.array(sorted(set(fg.subject_id.tolist())))
    n = len(fg)
    pred_age = np.empty(n)
    probs = {T: np.empty(n) for T in heads}
    decisions = {T: np.zeros(n, bool) for T in heads}
    rule = {T: np.zeros(n, bool) for T in heads} if cfg.age_only else None
    seen = np.zeros(n, int)
    fallbacks = 0
    t0 = time.perf_counter()
    for i, person in enumerate(people):
        rest = people[people != person]
        calib = np.random.default_rng(SEED + i).choice(rest, size=min(n_calibration, len(rest) - 1), replace=False)
        te_m = fg.subject_id == person
        va_m = np.isin(fg.subject_id, calib)
        tr_m = ~te_m & ~va_m
        if set(fg.subject_id[tr_m]) & {person} or set(fg.subject_id[va_m]) & {person}:
            raise LeakageError(f"pessoa {person} no treino ou na validação da própria rodada")
        tr, va, te = fg.take(tr_m), fg.take(va_m), fg.take(te_m)
        model = train(cfg, tr, va).model
        pv, pt, ptr = predict(model, va.X, heads), predict(model, te.X, heads), predict(model, tr.X, heads)
        pred_age[te_m] = pt.predicted_age
        seen[te_m] += 1
        for T in heads:
            probs[T][te_m] = pt.minor_prob[T]
            t, fb = _threshold(pv.minor_prob[T], va.age, T, ptr.minor_prob[T], tr.age)
            decisions[T][te_m] = decide(pt.minor_prob[T], t)
            fallbacks += fb
            if rule is not None:
                t_r, fb_r = _threshold(age_rule_score(pv.predicted_age), va.age, T,
                                       age_rule_score(ptr.predicted_age), tr.age)
                rule[T][te_m] = decide(age_rule_score(pt.predicted_age), t_r)
                fallbacks += fb_r
    if not (seen == 1).all():
        raise LeakageError("alguma foto não foi avaliada exatamente uma vez")

    metrics = {f"lopo.age.{k}": v for k, v in age_metrics(fg.age, pred_age).items()}
    for T in heads:
        y = fg.age < T
        metrics.update({f"lopo.h{T}.{k}_op": v for k, v in decision_metrics(y, decisions[T]).items()})
        metrics[f"lopo.h{T}.pr_auc"] = float(average_precision_score(y, probs[T])) if 0 < y.sum() < n else float("nan")
        metrics[f"lopo.h{T}.n_pos"] = float(y.sum())
        if rule is not None:
            metrics.update({f"lopo.h{T}_regra_idade.{k}_op": v for k, v in decision_metrics(y, rule[T]).items()})
    return LopoOutcome(metrics, len(people), fallbacks, time.perf_counter() - t0)


def main(argv: list[str] | None = None) -> None:
    from limiar.experiments.run import load_data

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=",".join(DEFAULT_RUNS))
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--synthetic-n", type=int, default=6000)
    ap.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    args = ap.parse_args(argv)
    mlflow.set_tracking_uri(args.tracking_uri)
    cache: dict[str, EmbeddingSet] = {}
    for name in args.runs.split(","):
        cfg = CONFIGS[name.strip()].with_seed(SEED)
        if cfg.backbone not in cache:
            cache[cfg.backbone] = load_data(cfg.backbone, args.synthetic, args.synthetic_n)
        data = cache[cfg.backbone]
        mlflow.set_experiment(cfg.experiment)
        with mlflow.start_run(run_name=f"{cfg.name}-lopo"):
            mlflow.set_tags({"protocolo": "B", "dados": "sinteticos" if args.synthetic else "reais", "config": cfg.name})
            mlflow.log_params({**cfg.to_params(), "backbone_weights_sha256": data.weights_sha256,
                               "git_commit": git_commit(), "pessoas_calibracao": CALIBRATION_PEOPLE})
            out = run_lopo(cfg, data)
            mlflow.log_metrics({**out.metrics, "lopo.pessoas": out.n_people,
                                "lopo.calibracao_fallback": out.fallbacks, "lopo.segundos": out.seconds})
        key = "lopo.h18_regra_idade.f2_op" if cfg.age_only else "lopo.h18.f2_op"
        print(f"{cfg.name} (LOPO, {out.n_people} pessoas): MAE {out.metrics['lopo.age.mae']:.2f} | F2@18 {out.metrics[key]:.3f}")


if __name__ == "__main__":
    main()
