"""Modelos Pydantic v2 que espelham `contracts/api/openapi.yaml` (components.schemas).

O teste de contrato (spec 008, CA1) valida toda resposta contra o próprio openapi.yaml, então
qualquer divergência entre estes modelos e o contrato quebra os testes.
"""

from __future__ import annotations

from datetime import datetime
from enum import IntEnum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

Backbone = Literal["farl-vit-b16", "clip-vit-b16"]
ThresholdAge = Literal[12, 13, 15, 16, 18, 21]


class ThresholdAgeQuery(IntEnum):
    """O mesmo enum para parâmetros de query: "18" chega como texto, e o Literal do Pydantic v2
    não converte texto em inteiro; o IntEnum converte."""

    T12 = 12
    T13 = 13
    T15 = 15
    T16 = 16
    T18 = 18
    T21 = 21


DeviceId = Annotated[str, Field(pattern=r"^totem-[a-z0-9-]{1,40}$")]
WeightsSha256 = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
Embedding = Annotated[list[float], Field(min_length=1, max_length=4096)]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")  # additionalProperties: false


class PredictRequest(Strict):
    backbone: Backbone
    weights_sha256: WeightsSha256
    embedding_dim: Annotated[int, Field(ge=1, le=4096)]
    embedding: Embedding


class PredictBatchItem(PredictRequest):
    event_id: str  # format uuid conferido em inference.py (o pydantic.UUID mudaria a serialização)


class ModelRef(BaseModel):
    name: str
    version: str
    run_id: str
    backbone: Backbone
    weights_sha256: str


class HeadConfig(BaseModel):
    threshold_age: ThresholdAge
    operating_threshold: float


class ValidationMetrics(BaseModel):
    mae: float
    f2_at_recall_99: dict[str, float] | None = None


class ModelInfo(ModelRef):
    embedding_dim: int
    heads: list[HeadConfig]
    loaded_at: datetime
    validation_metrics: ValidationMetrics


class HeadResult(BaseModel):
    threshold_age: ThresholdAge
    probability: float
    operating_threshold: float
    is_minor: bool


class PredictResult(BaseModel):
    predicted_age: float
    heads: list[HeadResult]


class PredictResponse(PredictResult):
    model: ModelRef
    latency_ms: float


class BatchResult(PredictResult):
    event_id: str


class PredictBatchResponse(BaseModel):
    model: ModelRef
    latency_ms: float
    results: list[BatchResult]


class Health(BaseModel):
    status: Literal["ok", "degraded"]
    db: Literal["ok", "error"]
    model_loaded: bool
    model: ModelRef | None = None


class PredictionModel(BaseModel):
    name: str
    version: str


class PredictionRecord(BaseModel):
    prediction_id: int
    event_id: str
    device_id: str
    received_at: datetime
    predicted_at: datetime
    latency_ms: float | None = None  # o contrato não aceita null: sai omitido (exclude_none)
    model: PredictionModel
    predicted_age: float
    heads: list[HeadResult]
    label_age: int | None = None


class PredictionList(BaseModel):
    items: list[PredictionRecord]


class HeadLiveMetrics(BaseModel):
    threshold_age: ThresholdAge
    n_minor_true: int
    n_adult_true: int
    recall: float | None = None
    false_adult_rate: float | None = None
    precision: float | None = None
    f2: float | None = None


class Device(BaseModel):
    device_id: str
    site_label: str | None = None
    status: Literal["online", "offline", "unknown"]
    last_status_at: datetime | None = None
    last_event_at: datetime | None = None
    events_in_window: int | None = None


class DeviceList(BaseModel):
    items: list[Device]


class LiveMetrics(BaseModel):
    window_start: datetime
    window_end: datetime
    n_events: int
    n_predicted: int
    n_rejected: int
    n_labeled: int
    events_per_minute: float
    latency_ms_p50: float | None = None
    latency_ms_p95: float | None = None
    mae: float | None = None
    heads: list[HeadLiveMetrics]
    devices: list[Device]
