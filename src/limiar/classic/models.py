"""Pipelines do scikit-learn, padrões, espaços do Optuna e grade do KNN (spec 003, plan §2–§3)."""

from __future__ import annotations

from itertools import product
from typing import Any

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import TransformedTargetRegressor
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    AdaBoostClassifier,
    AdaBoostRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from limiar import SEED

TASKS = ("idade", "menor18")
FAMILIES = ("linear", "knn", "arvore", "floresta", "adaboost", "mlp")
BASELINE = "linear"
MINOR_THRESHOLD = 18
PCA_CHOICES = (0, 32, 64, 128, 256)  # 0 = sem PCA
MLP_LAYERS = {"128": (128,), "256": (256,), "512": (512,), "256-128": (256, 128)}

# Plan §2: fixados antes dos resultados. "pca" = 0 significa sem PCA.
DEFAULTS: dict[str, dict[str, Any]] = {
    "linear": {"pca": 0, "C": 1.0},
    "knn": {"pca": 128, "n_neighbors": 15, "weights": "distance", "p": 2},
    "arvore": {"pca": 0, "max_depth": 12, "min_samples_leaf": 5},
    "floresta": {"pca": 0, "n_estimators": 300, "max_depth": None, "max_features": "sqrt", "min_samples_leaf": 2},
    "adaboost": {"pca": 64, "n_estimators": 100, "learning_rate": 0.5, "base_depth": 3},
    "mlp": {"pca": 0, "layers": "256", "alpha": 1e-4, "learning_rate_init": 1e-3},
}

# Plan §3: grade do Grid Search no KNN (16 avaliações).
KNN_GRID = [
    {"pca": pca, "n_neighbors": k, "weights": w, "p": 2}
    for k, w, pca in product((5, 15, 30, 60), ("uniform", "distance"), (64, 128))
]


class ClampedPCA(TransformerMixin, BaseEstimator):
    """PCA que usa min(n_components, n_amostras, n_atributos) componentes.

    Necessário no LOPO do FG-NET e em conjuntos pequenos, onde o treino pode ter menos
    amostras que os componentes pedidos. O número efetivo fica em `n_components_`.
    """

    def __init__(self, n_components: int = 64, random_state: int | None = None):
        self.n_components = n_components
        self.random_state = random_state

    def fit(self, X, y=None):
        self.n_components_ = int(min(self.n_components, X.shape[0], X.shape[1]))
        self.pca_ = PCA(n_components=self.n_components_, random_state=self.random_state).fit(X)
        return self

    def transform(self, X):
        return self.pca_.transform(X)


def params_for(family: str, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    if family not in DEFAULTS:
        raise ValueError(f"família desconhecida: {family}")
    return {**DEFAULTS[family], **(overrides or {})}


def _estimator(task: str, family: str, p: dict[str, Any]):
    reg = task == "idade"
    balanced = None if reg else "balanced"  # positivos (menores) são minoria: plan §3
    if family == "linear":
        return LinearRegression() if reg else LogisticRegression(C=p["C"], max_iter=2000, class_weight=balanced)
    if family == "knn":
        cls = KNeighborsRegressor if reg else KNeighborsClassifier
        return cls(n_neighbors=p["n_neighbors"], weights=p["weights"], p=p["p"], n_jobs=-1)
    if family == "arvore":
        kw = dict(max_depth=p["max_depth"], min_samples_leaf=p["min_samples_leaf"], random_state=SEED)
        return DecisionTreeRegressor(**kw) if reg else DecisionTreeClassifier(class_weight=balanced, **kw)
    if family == "floresta":
        kw = dict(
            n_estimators=p["n_estimators"], max_depth=p["max_depth"], max_features=p["max_features"],
            min_samples_leaf=p["min_samples_leaf"], n_jobs=-1, random_state=SEED,
        )
        return RandomForestRegressor(**kw) if reg else RandomForestClassifier(class_weight=balanced, **kw)
    if family == "adaboost":
        if reg:
            return AdaBoostRegressor(
                estimator=DecisionTreeRegressor(max_depth=p["base_depth"], random_state=SEED),
                n_estimators=p["n_estimators"], learning_rate=p["learning_rate"], random_state=SEED,
            )
        return AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=p["base_depth"], class_weight=balanced, random_state=SEED),
            n_estimators=p["n_estimators"], learning_rate=p["learning_rate"], random_state=SEED,
        )
    if family == "mlp":
        kw = dict(
            hidden_layer_sizes=MLP_LAYERS[p["layers"]], alpha=p["alpha"], learning_rate_init=p["learning_rate_init"],
            early_stopping=True, max_iter=300, random_state=SEED,
        )
        if reg:  # idade em anos: padronizar o alvo ajuda o MLP a convergir
            return TransformedTargetRegressor(regressor=MLPRegressor(**kw), transformer=StandardScaler())
        return MLPClassifier(**kw)
    raise ValueError(f"família desconhecida: {family}")


def build_pipeline(task: str, family: str, params: dict[str, Any] | None = None) -> Pipeline:
    """StandardScaler → PCA opcional → estimador. Ajustado sempre dentro do fold (Art. 5.3)."""
    if task not in TASKS:
        raise ValueError(f"tarefa desconhecida: {task}")
    p = params_for(family, params)
    steps: list[tuple[str, Any]] = [("scaler", StandardScaler())]
    if p.get("pca"):
        steps.append(("pca", ClampedPCA(n_components=int(p["pca"]), random_state=SEED)))
    steps.append(("model", _estimator(task, family, p)))
    return Pipeline(steps)


def suggest(trial, task: str, family: str) -> dict[str, Any]:
    """Espaços de busca do Optuna (plan §3). Os nomes coincidem com as chaves de DEFAULTS."""
    p: dict[str, Any] = {"pca": trial.suggest_categorical("pca", list(PCA_CHOICES))}
    if family == "linear":
        p["C"] = trial.suggest_float("C", 1e-3, 1e2, log=True) if task == "menor18" else 1.0
    elif family == "knn":
        p["n_neighbors"] = trial.suggest_int("n_neighbors", 3, 80, log=True)
        p["weights"] = trial.suggest_categorical("weights", ["uniform", "distance"])
        p["p"] = trial.suggest_categorical("p", [1, 2])
    elif family == "arvore":
        p["max_depth"] = trial.suggest_int("max_depth", 3, 30)
        p["min_samples_leaf"] = trial.suggest_int("min_samples_leaf", 1, 50, log=True)
    elif family == "floresta":
        p["n_estimators"] = trial.suggest_int("n_estimators", 100, 600, step=50)
        p["max_depth"] = trial.suggest_categorical("max_depth", [None, 10, 20, 40])
        p["max_features"] = trial.suggest_categorical("max_features", ["sqrt", "log2", 0.3])
        p["min_samples_leaf"] = trial.suggest_int("min_samples_leaf", 1, 10)
    elif family == "adaboost":
        p["n_estimators"] = trial.suggest_int("n_estimators", 50, 400)
        p["learning_rate"] = trial.suggest_float("learning_rate", 0.01, 1.0, log=True)
        p["base_depth"] = trial.suggest_int("base_depth", 1, 5)
    elif family == "mlp":
        p["layers"] = trial.suggest_categorical("layers", list(MLP_LAYERS))
        p["alpha"] = trial.suggest_float("alpha", 1e-6, 1e-2, log=True)
        p["learning_rate_init"] = trial.suggest_float("learning_rate_init", 1e-4, 1e-2, log=True)
    else:
        raise ValueError(f"família desconhecida: {family}")
    return p


def default_trial_params(task: str, family: str) -> dict[str, Any]:
    """Os padrões, no formato de `enqueue_trial` (só as chaves que o espaço sugere)."""
    d = dict(DEFAULTS[family])
    if family == "linear" and task == "idade":
        return {"pca": d["pca"]}
    return d
