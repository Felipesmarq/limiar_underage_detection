"""Modelo MLflow `pyfunc` servível pela API (spec 004, R17; contracts/api/openapi.yaml).

Entrada: matriz (n, 512) float32 de embeddings L2-normalizados.
Saída: DataFrame com `predicted_age` e `p_<T>` = P(idade < T) para cada cabeça.
Os metadados (`limiar_model.json`) trazem os campos de `ModelInfo` do contrato da API.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
import torch
from mlflow.models import ModelSignature
from mlflow.types import ColSpec, Schema, TensorSpec

import limiar
from limiar.config import ExperimentConfig
from limiar.models.multitask import MultiAgeNet, predict

METADATA_FILE = "limiar_model.json"
STATE_FILE = "state_dict.pt"


class LimiarMultitaskModel(mlflow.pyfunc.PythonModel):
    def load_context(self, context) -> None:
        meta = json.loads(Path(context.artifacts["metadata"]).read_text(encoding="utf-8"))
        net = MultiAgeNet(
            dim=meta["embedding_dim"],
            trunk=meta["trunk"],
            hidden=meta["hidden"],
            heads=tuple(meta["trained_heads"]),
        )
        net.load_state_dict(torch.load(context.artifacts["state_dict"], weights_only=True))
        net.eval()
        self.net = net
        self.metadata = meta
        self.heads = tuple(h["threshold_age"] for h in meta["heads"])

    def predict(self, context, model_input, params=None):  # sem type hints: o MLflow tentaria inferir a assinatura deles
        X = model_input.to_numpy() if isinstance(model_input, pd.DataFrame) else model_input
        X = np.asarray(X, dtype=np.float32)
        if X.ndim != 2 or X.shape[1] != self.metadata["embedding_dim"]:
            raise ValueError(f"esperado (n, {self.metadata['embedding_dim']}), recebido {X.shape}")
        p = predict(self.net, X, self.heads)
        return pd.DataFrame(
            {"predicted_age": p.predicted_age, **{f"p_{T}": p.minor_prob[T] for T in self.heads}}
        )


def build_metadata(
    cfg: ExperimentConfig,
    embedding_dim: int,
    weights_sha256: str,
    operating_thresholds: dict[int, float],
    val_mae: float,
    val_f2: dict[int, float],
) -> dict[str, Any]:
    return {
        "config": cfg.name,
        "experiment": cfg.experiment,
        "backbone": cfg.backbone,
        "weights_sha256": weights_sha256,
        "embedding_dim": embedding_dim,
        "trunk": cfg.trunk,
        "hidden": cfg.hidden,
        "trained_heads": list(cfg.heads),
        "heads": [
            {"threshold_age": T, "operating_threshold": float(t)}
            for T, t in sorted(operating_thresholds.items())
        ],
        "validation_metrics": {
            "mae": float(val_mae),
            "f2_at_recall_99": {str(T): float(v) for T, v in sorted(val_f2.items())},
        },
    }


def log_pyfunc(
    net: MultiAgeNet, metadata: dict[str, Any], input_example: np.ndarray, name: str = "model"
):
    """Loga o modelo no run ativo do MLflow e devolve o ModelInfo do MLflow."""
    heads = [h["threshold_age"] for h in metadata["heads"]]
    signature = ModelSignature(
        inputs=Schema([TensorSpec(np.dtype(np.float32), (-1, metadata["embedding_dim"]))]),
        outputs=Schema(
            [ColSpec("float", "predicted_age")] + [ColSpec("float", f"p_{T}") for T in heads]
        ),
    )
    with tempfile.TemporaryDirectory() as tmp:
        state_path = Path(tmp) / STATE_FILE
        meta_path = Path(tmp) / METADATA_FILE
        torch.save(net.state_dict(), state_path)
        meta_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
        return mlflow.pyfunc.log_model(
            name=name,
            python_model=LimiarMultitaskModel(),
            artifacts={"state_dict": str(state_path), "metadata": str(meta_path)},
            signature=signature,
            input_example=np.asarray(input_example, dtype=np.float32),
            code_paths=[str(Path(limiar.__file__).parent)],
            pip_requirements=[
                f"torch=={torch.__version__.split('+')[0]}",
                f"numpy=={np.__version__}",
                f"pandas=={pd.__version__}",
                f"mlflow=={mlflow.__version__}",
            ],
        )
