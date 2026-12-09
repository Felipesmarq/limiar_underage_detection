# 003 — Modelagem clássica: plano

Status: **aprovada** · Spec: [`spec.md`](spec.md)

## 1. Arquivos

| Arquivo | Responsabilidade |
|---|---|
| `src/limiar/data/embeddings.py` | R1: `load_embeddings(backbone)` do Postgres para `EmbeddingSet`, com checagens e cache `.npz` (também é a tarefa T11 da spec 004) |
| `src/limiar/classic/models.py` | Fábrica de pipelines, hiperparâmetros padrão, espaços do Optuna e grade do KNN |
| `src/limiar/classic/validation.py` | Protocolos: holdout, k-fold e LOPO, com o limiar de operação e as métricas |
| `src/limiar/classic/selection.py` | Regra de seleção do R9 |
| `src/limiar/classic/search.py` | Estudo do Optuna e Grid Search, avaliados pelo k-fold |
| `src/limiar/classic/run.py` | CLI `python -m limiar.classic.run --experiment {01-baseline,02-comparacao-modelos,03-otimizacao-hiperparametros} [--synthetic] [--n-trials 30] [--timeout-min 45]` |
| `src/limiar/classic/report.py` | Tabela `reports/tabelas/comparacao_003.md` montada a partir dos runs |
| `tests/unit/test_classic_*.py`, `tests/db/test_embeddings_loader.py`, `tests/integration/test_classic_run.py` | CA1–CA7 |

## 2. Hiperparâmetros padrão (experimento 02)

Fixados antes dos resultados. Usados também como ponto de partida do Optuna (`enqueue_trial`).

| Família | Padrão |
|---|---|
| `linear` | regressão: `LinearRegression()`; classificação: `LogisticRegression(C=1.0, max_iter=2000)` |
| `knn` | `n_neighbors=15, weights="distance"`, PCA 128 |
| `arvore` | `max_depth=12, min_samples_leaf=5` |
| `floresta` | `n_estimators=300, max_features="sqrt", min_samples_leaf=2, n_jobs=-1` |
| `adaboost` | 100 estimadores (árvores de profundidade 3), `learning_rate=0.5`, PCA 64 |
| `mlp` | `hidden_layer_sizes=(256,), alpha=1e-4, early_stopping=True, max_iter=300` |

O PCA entra antes do KNN e do AdaBoost porque os dois sofrem com 512 dimensões: o KNN pela distância, o AdaBoost pelo custo. As outras famílias usam os 512 componentes.

## 3. Espaços de busca (Optuna, R10)

| Família | Espaço |
|---|---|
| todas | `pca ∈ {0 (sem), 32, 64, 128, 256}` |
| `knn` | `n_neighbors ∈ [3, 80]` (log), `weights ∈ {uniform, distance}`, `p ∈ {1, 2}` |
| `arvore` | `max_depth ∈ [3, 30]`, `min_samples_leaf ∈ [1, 50]` (log) |
| `floresta` | `n_estimators ∈ [100, 600]` (passo 50), `max_depth ∈ {None, 10, 20, 40}`, `max_features ∈ {sqrt, log2, 0.3}`, `min_samples_leaf ∈ [1, 10]` |
| `adaboost` | `n_estimators ∈ [50, 400]`, `learning_rate ∈ [0.01, 1.0]` (log), profundidade da árvore base ∈ [1, 5] |
| `mlp` | camadas ∈ {(128,), (256,), (512,), (256, 128)}, `alpha ∈ [1e-6, 1e-2]` (log), `learning_rate_init ∈ [1e-4, 1e-2]` (log) |
| `linear` (só classificação) | `C ∈ [1e-3, 1e2]` (log) |

Na `menor18`, os classificadores usam `class_weight="balanced"` quando o estimador aceita. A busca não decide isso: os positivos são minoria, e a decisão vale para todas as famílias.

**Grade do KNN (Grid Search):** `n_neighbors ∈ {5, 15, 30, 60}` × `weights ∈ {uniform, distance}` × `pca ∈ {64, 128}`, ou seja, 16 avaliações.

## 4. Decisões

- **Escore de classificação** para o limiar de operação: `predict_proba[:, 1]` (probabilidade de ser menor). Na `idade`, não há limiar.
- **Limiar:** a mesma função da spec 004 (`threshold_for_recall`, maior t com recall ≥ 0,99, em float32), escolhida no conjunto de calibração de cada protocolo (spec, R4 e R5).
- **Objetivo do Optuna:** minimizar o MAE médio do k-fold (`idade`) ou maximizar o F2 médio do k-fold (`menor18`). Tentativas com erro (por exemplo, falta de memória) são registradas como falha e não param o estudo.
- **LOPO:** as pessoas de calibração são sorteadas com `np.random.default_rng(42 + i)` na rodada i. Com classificadores, uma pessoa sem nenhum menor ainda tem a idade avaliada, e as métricas binárias saem do conjunto juntado das 82 rodadas.
- **Paralelismo:** `n_jobs=-1` só onde o scikit-learn paraleliza por dentro (floresta, KNN). Os folds rodam em sequência, para o consumo de RAM ficar previsível (Art. 1.4).
- **Rastreabilidade:** cada run guarda o `weights_sha256` dos embeddings, o commit e o número de amostras.
- **PCA limitado (`ClampedPCA`):** usa min(componentes pedidos, amostras, atributos). No LOPO do FG-NET e em conjuntos pequenos, o treino pode ter menos amostras que os componentes do espaço de busca. O número efetivo fica no próprio objeto (`n_components_`). O MLflow 3.18 serializa com o skops, então o tipo é declarado como confiável no `log_model`.
- **BLAS com 4 threads:** treino e predição rodam dentro de `threadpool_limits(4, "blas")`. Na CPU de referência (núcleos P e E, 12 threads), o OpenBLAS com 12 threads deixou um PCA de 420×512 ~15 vezes mais lento (285 ms contra 16 ms).

## 5. Custo estimado (embeddings reais, ~16,6 mil × 512)

O k-fold do experimento 02 treina 6 famílias × 2 tarefas × 5 folds = 60 vezes, e a floresta domina o tempo. O 03 é limitado por `n_trials` e pelo tempo de cada estudo (2 tarefas × 2 famílias × 45 min no pior caso, mais o Grid Search). O tempo real medido vai para o diário de bordo.
