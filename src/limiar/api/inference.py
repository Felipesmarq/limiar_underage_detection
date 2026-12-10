"""Validação e montagem das respostas de inferência (spec 008, R4–R6)."""

from __future__ import annotations

import math
import time
import uuid
from typing import Any

import numpy as np
from pydantic import ValidationError

from limiar.api.champion import ChampionModel
from limiar.api.schemas import PredictBatchItem, PredictRequest
from limiar.evaluation.operating_point import decide

NORM_TOLERANCE = 1e-3  # a mesma do contrato MQTT
MAX_BATCH = 256


class ApiError(Exception):
    """Vira um `Problem` (RFC 9457) com o status e os campos extras."""

    def __init__(self, status: int, title: str, detail: str = "", **extra: Any):
        super().__init__(detail or title)
        self.status, self.title, self.detail, self.extra = status, title, detail, extra


def require_model(model: ChampionModel | None) -> ChampionModel:
    if model is None:
        raise ApiError(503, "Nenhum modelo champion disponível",
                       "o Model Registry não tem o alias champion (a spec 007 promove o modelo)")
    return model


def _embedding_problem(item: PredictRequest, model: ChampionModel) -> tuple[str, str] | None:
    """R4, passos 3 e 4. Devolve (motivo, detalhe) ou None."""
    n = len(item.embedding)
    if n != item.embedding_dim or n != model.embedding_dim:
        return "embedding_len", f"len(embedding)={n}, embedding_dim={item.embedding_dim}, modelo={model.embedding_dim}"
    norm = math.sqrt(math.fsum(x * x for x in item.embedding))
    if not abs(norm - 1.0) < NORM_TOLERANCE:
        return "not_normalized", f"‖embedding‖₂ = {norm:.6f}"
    return None


def _check_backbone(items: list[PredictRequest], model: ChampionModel) -> None:
    """R4, passo 2 (e R5): 409 se o backbone ou os pesos não forem os do champion."""
    for it in items:
        if it.backbone != model.backbone or it.weights_sha256 != model.weights_sha256:
            raise ApiError(
                409, "Backbone diferente do modelo champion",
                f"recebido {it.backbone}/{it.weights_sha256[:12]}…; champion {model.backbone}/{model.weights_sha256[:12]}…",
            )


def _results(model: ChampionModel, X: np.ndarray) -> list[dict]:
    ages, probs = model.predict(X)
    out = []
    for i in range(len(X)):
        heads = []
        for T, thr in model.heads:
            p = float(np.float32(probs[T][i]))  # float32, como no banco (ck_is_minor_consistent)
            heads.append({"threshold_age": T, "probability": min(max(p, 0.0), 1.0),
                          "operating_threshold": float(np.float32(thr)),
                          "is_minor": bool(decide(np.array([p]), thr)[0])})
        out.append({"predicted_age": float(ages[i]), "heads": heads})
    return out


def predict_one(model: ChampionModel | None, req: PredictRequest) -> dict:
    t0 = time.perf_counter()
    model = require_model(model)
    _check_backbone([req], model)
    problem = _embedding_problem(req, model)
    if problem:
        raise ApiError(422, "Entrada inválida", problem[1], reason=problem[0])
    result = _results(model, np.asarray([req.embedding], dtype=np.float32))[0]
    return {**result, "model": model.ref(), "latency_ms": (time.perf_counter() - t0) * 1000}


def predict_batch(model: ChampionModel | None, body: Any) -> dict:
    """R5. O corpo chega cru para o 422 conseguir apontar os itens em `invalid_items`."""
    t0 = time.perf_counter()
    model = require_model(model)
    if not isinstance(body, dict) or set(body) != {"items"} or not isinstance(body["items"], list):
        raise ApiError(422, "Entrada inválida", "o corpo precisa ser {\"items\": [...]} e nada mais")
    raw_items = body["items"]
    if not 1 <= len(raw_items) <= MAX_BATCH:
        raise ApiError(422, "Entrada inválida", f"o lote precisa ter de 1 a {MAX_BATCH} itens (recebidos {len(raw_items)})")

    items: list[PredictBatchItem | None] = []
    invalid: list[dict] = []
    for i, raw in enumerate(raw_items):
        try:
            it = PredictBatchItem.model_validate(raw)
            uuid.UUID(it.event_id)
            items.append(it)
        except (ValidationError, ValueError) as e:
            items.append(None)
            event_id = raw.get("event_id") if isinstance(raw, dict) else None
            entry = {"index": i, "reason": "schema", "detail": str(e).splitlines()[0][:300]}
            if isinstance(event_id, str):
                try:
                    uuid.UUID(event_id)
                    entry["event_id"] = event_id
                except ValueError:
                    pass
            invalid.append(entry)
    if invalid:
        raise ApiError(422, "Lote com itens inválidos", f"{len(invalid)} item(ns) fora do schema", invalid_items=invalid)

    _check_backbone(items, model)
    for i, it in enumerate(items):
        problem = _embedding_problem(it, model)
        if problem:
            invalid.append({"index": i, "event_id": it.event_id, "reason": problem[0], "detail": problem[1]})
    if invalid:
        raise ApiError(422, "Lote com itens inválidos", f"{len(invalid)} item(ns) inválido(s)", invalid_items=invalid)

    X = np.asarray([it.embedding for it in items], dtype=np.float32)
    results = [{**r, "event_id": it.event_id} for r, it in zip(_results(model, X), items)]
    return {"model": model.ref(), "latency_ms": (time.perf_counter() - t0) * 1000, "results": results}
