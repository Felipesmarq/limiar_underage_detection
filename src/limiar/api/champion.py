"""O modelo servido: sempre o alias `champion` do Model Registry (Art. 6.4; spec 008, R1–R3)."""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np

log = logging.getLogger("limiar.api")

ALIAS = "champion"


@dataclass
class ChampionModel:
    name: str
    version: str
    metadata: dict  # limiar_model.json (spec 004, R17)
    pyfunc: object  # tem .predict(ndarray) -> DataFrame com predicted_age e p_<T>
    loaded_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    @property
    def run_id(self) -> str:
        return self.metadata.get("run_id", "")

    @property
    def backbone(self) -> str:
        return self.metadata["backbone"]

    @property
    def weights_sha256(self) -> str:
        return self.metadata["weights_sha256"]

    @property
    def embedding_dim(self) -> int:
        return int(self.metadata["embedding_dim"])

    @property
    def heads(self) -> list[tuple[int, float]]:
        return [(int(h["threshold_age"]), float(h["operating_threshold"])) for h in self.metadata["heads"]]

    def ref(self) -> dict:
        return {"name": self.name, "version": self.version, "run_id": self.run_id,
                "backbone": self.backbone, "weights_sha256": self.weights_sha256}

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, dict[int, np.ndarray]]:
        df = self.pyfunc.predict(np.asarray(X, dtype=np.float32))
        return df["predicted_age"].to_numpy(dtype=np.float64), {
            T: df[f"p_{T}"].to_numpy(dtype=np.float64) for T, _ in self.heads
        }


class StaticProvider:
    """Champion fixo (testes)."""

    def __init__(self, model: ChampionModel | None):
        self.current = model

    def refresh(self) -> bool:
        return False


class MlflowChampionProvider:
    """Carrega `models:/<nome>@champion` e troca de forma atômica quando o alias muda (R3)."""

    def __init__(self, name: str = "limiar-multitask"):
        self.name = name
        self.current: ChampionModel | None = None
        self._lock = threading.Lock()

    def refresh(self) -> bool:
        import mlflow
        from mlflow.exceptions import MlflowException

        client = mlflow.MlflowClient()
        try:
            mv = client.get_model_version_by_alias(self.name, ALIAS)
        except MlflowException as e:
            if "RESOURCE_DOES_NOT_EXIST" in str(e) or "not found" in str(e).lower():
                if self.current is not None:
                    log.warning("o alias %s de %s sumiu; a API deixa de servir modelo", ALIAS, self.name)
                self.current = None
                return False
            log.warning("MLflow indisponível (%s); mantendo o modelo atual", e)
            return False
        except Exception as e:  # rede, servidor fora do ar
            log.warning("MLflow indisponível (%s); mantendo o modelo atual", e)
            return False

        if self.current is not None and self.current.version == str(mv.version):
            return False
        with self._lock:
            # Carrega pela versão (não pelo alias) para não pegar uma troca no meio do caminho.
            pyfunc = mlflow.pyfunc.load_model(f"models:/{self.name}/{mv.version}")
            meta = dict(pyfunc.unwrap_python_model().metadata)
            model = ChampionModel(self.name, str(mv.version), meta, pyfunc)
            old, self.current = self.current, model  # troca atômica: só depois de carregar tudo
        log.info("champion %s v%s carregado (antes: %s)", self.name, mv.version, old.version if old else "nenhum")
        return True
