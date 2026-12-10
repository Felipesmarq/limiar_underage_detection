"""Aplicação FastAPI que implementa contracts/api/openapi.yaml (spec 008)."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
from dataclasses import dataclass, field
from datetime import datetime
from typing import Annotated, Any

from fastapi import FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.concurrency import run_in_threadpool

from limiar.api import queries
from limiar.api.inference import ApiError, predict_batch, predict_one, require_model
from limiar.api.schemas import (
    DeviceId, DeviceList, Health, LiveMetrics, ModelInfo, PredictBatchResponse, PredictionList,
    PredictRequest, PredictResponse, ThresholdAgeQuery,
)
from limiar.settings import database_url

log = logging.getLogger("limiar.api")
PROBLEM = "application/problem+json"


@dataclass
class ApiSettings:
    database_url: str = field(default_factory=database_url)
    model_name: str = field(default_factory=lambda: os.environ.get("LIMIAR_API_MODEL_NAME", "limiar-multitask"))
    refresh_s: float = field(default_factory=lambda: float(os.environ.get("LIMIAR_API_MODEL_REFRESH_S", "60")))


def problem(status: int, title: str, detail: str = "", **extra: Any) -> JSONResponse:
    body = {"type": "about:blank", "title": title, "status": status, **({"detail": detail} if detail else {}), **extra}
    return JSONResponse(body, status_code=status, media_type=PROBLEM)


def create_app(settings: ApiSettings | None = None, provider=None) -> FastAPI:
    s = settings or ApiSettings()
    if provider is None:
        from limiar.api.champion import MlflowChampionProvider

        provider = MlflowChampionProvider(s.model_name)

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI):
        async def refresher():
            while True:
                try:
                    await run_in_threadpool(provider.refresh)
                except Exception:  # nunca derruba a API; o próximo ciclo tenta de novo
                    log.exception("falha ao atualizar o champion")
                await asyncio.sleep(s.refresh_s)

        task = asyncio.create_task(refresher())
        try:
            yield
        finally:
            task.cancel()

    app = FastAPI(title="Limiar — API de inferência", version="1.0.0", lifespan=lifespan)
    app.state.provider = provider
    app.state.settings = s

    # --- erros: tudo em application/problem+json (R7) ---------------------------------
    @app.exception_handler(ApiError)
    async def _api_error(request: Request, exc: ApiError):
        return problem(exc.status, exc.title, exc.detail, **exc.extra)

    @app.exception_handler(RequestValidationError)
    async def _validation(request: Request, exc: RequestValidationError):
        errs = exc.errors()
        detail = "; ".join(f"{'/'.join(map(str, e.get('loc', ())))}: {e.get('msg')}" for e in errs[:5])
        return problem(422, "Entrada inválida", detail)

    @app.exception_handler(StarletteHTTPException)
    async def _http(request: Request, exc: StarletteHTTPException):
        return problem(exc.status_code, str(exc.detail))

    # --- sistema ----------------------------------------------------------------------
    @app.get("/v1/health", response_model=Health, response_model_exclude_none=True)
    async def get_health():
        model = provider.current
        db = "ok" if await run_in_threadpool(queries.db_ok, s.database_url) else "error"
        return {"status": "ok" if db == "ok" and model else "degraded", "db": db,
                "model_loaded": model is not None, "model": model.ref() if model else None}

    @app.get("/v1/model", response_model=ModelInfo, response_model_exclude_none=True)
    async def get_model():
        m = require_model(provider.current)
        return {**m.ref(), "embedding_dim": m.embedding_dim, "loaded_at": m.loaded_at,
                "heads": [{"threshold_age": T, "operating_threshold": t} for T, t in m.heads],
                "validation_metrics": m.metadata["validation_metrics"]}

    # --- inferência -------------------------------------------------------------------
    @app.post("/v1/predict", response_model=PredictResponse)
    async def predict(req: PredictRequest):
        return await run_in_threadpool(predict_one, provider.current, req)

    @app.post("/v1/predict/batch", response_model=PredictBatchResponse)
    async def predict_batch_route(request: Request):
        try:
            body = await request.json()
        except ValueError:
            raise ApiError(422, "Entrada inválida", "o corpo não é JSON válido")
        return await run_in_threadpool(predict_batch, provider.current, body)

    # --- consulta ---------------------------------------------------------------------
    @app.get("/v1/predictions", response_model=PredictionList, response_model_exclude_none=True)
    async def list_predictions(
        device_id: DeviceId | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
        threshold_age: ThresholdAgeQuery | None = None,
        only_minor: bool = False,
        limit: Annotated[int, Query(ge=1, le=1000)] = 100,
    ):
        items = await run_in_threadpool(
            queries.list_predictions, s.database_url, device_id=device_id, since=since, until=until,
            threshold_age=int(threshold_age) if threshold_age is not None else None, only_minor=only_minor,
            limit=limit,
        )
        return {"items": items}

    @app.get("/v1/metrics/live", response_model=LiveMetrics, response_model_exclude_none=True)
    async def live(window_minutes: Annotated[int, Query(ge=1, le=1440)] = 60):
        m = provider.current
        champion = (m.name, m.version, [T for T, _ in m.heads]) if m else None
        return await run_in_threadpool(queries.live_metrics, s.database_url, window_minutes, champion)

    @app.get("/v1/devices", response_model=DeviceList, response_model_exclude_none=True)
    async def devices():
        return {"items": await run_in_threadpool(queries.list_devices, s.database_url)}

    return app


def main() -> None:
    import uvicorn

    logging.basicConfig(level=os.environ.get("LIMIAR_LOG_LEVEL", "INFO"),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    uvicorn.run(create_app(), host="0.0.0.0", port=int(os.environ.get("LIMIAR_API_PORT_INTERNAL", "8000")),
                log_level="info")
