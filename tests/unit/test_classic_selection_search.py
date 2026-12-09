from limiar.classic.search import best_of, grid_search_knn, optuna_search, SearchResult
from limiar.classic.selection import Candidate, select_for_optimization
from limiar.data.synthetic import make_synthetic


def test_selection_idade_lower_is_better_with_tiebreak():
    c = [Candidate("linear", 1.0, 1.0), Candidate("knn", 3.0, 5.0), Candidate("floresta", 3.0, 4.0),
         Candidate("mlp", 3.5, 1.0), Candidate("arvore", 6.0, 6.0)]
    assert select_for_optimization("idade", c) == ["floresta", "knn"]  # baseline fora; empate pelo RMSE


def test_selection_menor18_higher_is_better_with_tiebreak():
    c = [Candidate("linear", 0.99, 0.99), Candidate("knn", 0.80, 0.70), Candidate("mlp", 0.85, 0.60),
         Candidate("floresta", 0.85, 0.90), Candidate("adaboost", 0.50, 0.95)]
    assert select_for_optimization("menor18", c) == ["floresta", "mlp"]


def test_search_is_deterministic():
    """CA5: mesma seed, mesmo resultado (Optuna com 3 tentativas e Grid Search)."""
    d = make_synthetic(n=600, seed=5)
    a = optuna_search("idade", "arvore", d, n_trials=3, timeout_s=None)
    b = optuna_search("idade", "arvore", d, n_trials=3, timeout_s=None)
    assert (a.best_value, a.best_params) == (b.best_value, b.best_params) and a.n_evaluations == 3
    assert a.history[0][0]["max_depth"] == 12  # a primeira tentativa são os padrões do plan
    g1, g2 = grid_search_knn("menor18", d), grid_search_knn("menor18", d)
    assert (g1.best_value, g1.best_params, g1.n_evaluations) == (g2.best_value, g2.best_params, 16)


def test_best_of_respects_direction():
    r = lambda fam, v, task: SearchResult("optuna", task, fam, {}, v, 1, 0.0)
    assert best_of([r("knn", 2.0, "idade"), r("mlp", 1.5, "idade")]).family == "mlp"
    assert best_of([r("knn", 0.8, "menor18"), r("mlp", 0.9, "menor18")]).family == "mlp"
