"""Cliente da API (spec 008) para o dashboard. Só GET, com timeout curto (spec 009, R1–R2)."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request


class ApiUnavailable(RuntimeError):
    pass


class ApiClient:
    def __init__(self, base_url: str | None = None, timeout: float = 4.0):
        self.base = (base_url or os.environ.get("LIMIAR_API_URL", "http://api:8000")).rstrip("/")
        self.timeout = timeout

    def _get(self, path: str, params: dict | None = None, allow_503: bool = False):
        url = self.base + path + ("?" + urllib.parse.urlencode(params) if params else "")
        try:
            with urllib.request.urlopen(url, timeout=self.timeout) as r:  # noqa: S310 (URL da configuração)
                return json.load(r)
        except urllib.error.HTTPError as e:
            if allow_503 and e.code == 503:
                return None
            raise ApiUnavailable(f"{path}: HTTP {e.code}") from e
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise ApiUnavailable(f"API inacessível em {self.base}: {e}") from e

    def health(self) -> dict:
        return self._get("/v1/health")

    def model(self) -> dict | None:
        """None quando não há champion (503)."""
        return self._get("/v1/model", allow_503=True)

    def live(self, window_minutes: int) -> dict:
        return self._get("/v1/metrics/live", {"window_minutes": window_minutes})

    def predictions(self, limit: int = 1000) -> list[dict]:
        return self._get("/v1/predictions", {"limit": limit})["items"]

    def devices(self) -> list[dict]:
        return self._get("/v1/devices")["items"]
