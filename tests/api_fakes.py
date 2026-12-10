"""Champion falso compartilhado pelos testes da API (spec 008) e da batch_inference (spec 007)."""

import numpy as np
import pandas as pd


class FakePyfunc:
    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        out = {"predicted_age": 20 + 100 * X[:, 0]}
        for T in (12, 18):
            out[f"p_{T}"] = 1 / (1 + np.exp(-50 * X[:, 1] + (T - 15)))
        return pd.DataFrame(out)
