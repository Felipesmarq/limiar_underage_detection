# 003 — Modelagem clássica: baseline, comparação, validação e otimização

Status: **concluída** · Depende de: 001 (splits e folds), 002 (embeddings), constituição Art. 4–6, ADRs 0005, 0006, 0008 · Experimentos MLflow: `01-baseline`, `02-comparacao-modelos`, `03-otimizacao-hiperparametros`

## 1. Por quê

A disciplina exige: um baseline, pelo menos 3 modelos comparados, holdout, k-fold, Leave-One-Out e otimização de hiperparâmetros (plano 000, seção 5). Esta spec atende tudo isso com modelos do scikit-learn sobre os mesmos embeddings FaRL que o MLP do paper usa (spec 004). Assim, a pergunta "o MLP multitarefa compensa?" tem uma referência honesta.

## 2. Tarefas de aprendizado

| Tarefa | Alvo | Métrica principal (Art. 4) | Métricas de apoio |
|---|---|---|---|
| `idade` | idade em anos (regressão) | MAE | RMSE; MAE por faixa (0–12, 13–17, 18–21, 22+) |
| `menor18` | idade < 18 (classificação binária; positivo = menor) | F2 no ponto de operação com recall 0,99 | precisão e especificidade nesse ponto; PR-AUC; recall, precisão e F2 no limiar 0,5 |

A tarefa `menor18` corresponde à cabeça T = 18 do paper. As outras cabeças ficam com a spec 004.

## 3. Modelos

| Família | `idade` | `menor18` | Papel |
|---|---|---|---|
| `linear` | `LinearRegression` | `LogisticRegression` | **Baseline** |
| `knn` | `KNeighborsRegressor` | `KNeighborsClassifier` | comparado |
| `arvore` | `DecisionTreeRegressor` | `DecisionTreeClassifier` | comparado |
| `floresta` | `RandomForestRegressor` | `RandomForestClassifier` | comparado |
| `adaboost` | `AdaBoostRegressor` | `AdaBoostClassifier` | comparado |
| `mlp` | `MLPRegressor` | `MLPClassifier` | comparado |

Todo modelo é um `sklearn.pipeline.Pipeline`: `StandardScaler` → `PCA` opcional → estimador. Assim o pré-processamento que aprende algo dos dados é ajustado **dentro de cada fold** (Art. 5.3). `random_state = 42` em todo estimador que o aceita (Art. 5.4).

## 4. Requisitos

### Dados

- **R1 — Carregamento.** Os embeddings FaRL vêm de `ml.bootstrap_embedding` com `ml.bootstrap_sample` (tarefa T11 da spec 004, implementada aqui e compartilhada). O carregamento confere:
  - que todos os embeddings do backbone têm o mesmo `weights_sha256`;
  - que nenhum `sample_id` aparece em dois splits;
  - que cada amostra de treino tem um fold de 0 a 4.

  Um cache `.npz` em `data/processed/cache/`, indexado por backbone e hash, evita reler o banco.
- **R2 — Sintético.** Todos os comandos aceitam `--synthetic` (mesmo gerador da spec 004), para testes e demonstrações sem os dados.

### Protocolos de validação

- **R3 — Holdout.** Treino no `train` completo, limiar de operação escolhido no `val` e avaliação no `test` do UTKFace.
- **R4 — k-fold (k = 5).** Usa os folds da spec 001, estratificados por faixa de idade. Em cada fold k:
  - treino nos outros 4 folds;
  - limiar de operação escolhido no split `val`, que não pertence a nenhum fold;
  - avaliação no fold k.

  O resultado é a média ± desvio-padrão dos 5 folds. **Toda comparação e seleção de modelo usa só este protocolo** (R7, R9).
- **R5 — Leave-One-Person-Out no FG-NET (protocolo B, ADR 0008).** São 82 rodadas; em cada uma, todas as fotos de uma pessoa ficam de fora. Os hiperparâmetros são os escolhidos no UTKFace, sem nenhum ajuste no FG-NET. Em cada rodada, 8 das 81 pessoas de treino (sorteadas com a seed 42 e o índice da rodada) servem para escolher o limiar. As predições das 82 rodadas são juntadas e avaliadas uma vez. Para garantir que não há vazamento, o protocolo confere em cada rodada que nenhuma pessoa está ao mesmo tempo no treino e no teste.
- **R6 — Teste externo (protocolo A).** O modelo final (R10) é treinado no `train` do UTKFace e avaliado **uma vez** no `test` do UTKFace e no FG-NET inteiro (Art. 4).

### Experimentos

- **R7 — `01-baseline`.** `linear` nas duas tarefas: k-fold (R4) e holdout (R3).
- **R8 — `02-comparacao-modelos`.** As 6 famílias, com hiperparâmetros padrão fixados no plan, nas duas tarefas, em k-fold (R4). Também registra o tempo de treino por fold.
- **R9 — Regra de seleção (fixada antes dos resultados).** Em cada tarefa, os **2 melhores** não lineares pela métrica principal média do k-fold vão para a otimização. Empates na métrica principal são desfeitos pela métrica de apoio: RMSE na `idade`, PR-AUC na `menor18`.
- **R10 — `03-otimizacao-hiperparametros`.**
  - **Optuna:** TPE (`TPESampler(seed=42)`) sobre os 2 modelos escolhidos em cada tarefa, com espaços de busca fixados no plan para as 5 famílias. Cada tentativa é avaliada pelo k-fold do R4. O orçamento é de `n_trials` = 30 e 45 min por estudo; os dois são parâmetros da CLI.
  - **Grid Search:** no KNN, nas duas tarefas, com uma grade fixada no plan e avaliada pelo mesmo k-fold. Isso permite comparar as duas estratégias pelo melhor valor atingido, pelo número de avaliações e pelo tempo.
  - **Modelo final de cada tarefa:** a melhor configuração encontrada. Ele passa pelos protocolos A (R6) e B (R5).
- **R11 — Registro (Art. 6).**
  - Cada avaliação vira um run com parâmetros, métricas por fold e agregadas, e tempo. Cada estudo do Optuna é um run-pai com uma tentativa por run-filho.
  - Os modelos finais são logados com `mlflow.sklearn` e têm os gráficos da spec 004 (matriz de confusão, curva PR e resíduos).
  - Uma tabela `reports/tabelas/comparacao_003.md` reúne baseline × modelos × otimizados, com os `run_id`s.

### Fora do escopo

- Cabeças 12, 13, 15, 16 e 21 (spec 004).
- Backbone CLIP (spec 004, experimento 06).
- Servir modelos clássicos pela API: o `champion` vem da spec 004.

## 5. Critérios de aceite

| ID | Critério |
|---|---|
| CA1 | Com dados sintéticos, os experimentos 01, 02 e 03 rodam do começo ao fim e geram os runs, as métricas e a tabela do R11 |
| CA2 | Em toda avaliação k-fold, o scaler e o PCA são ajustados só com os dados de treino do fold. O teste confere que o `Pipeline` é refeito a cada fold e que a média aprendida pelo scaler é a dos 4 folds de treino |
| CA3 | O limiar de operação nunca usa o conjunto avaliado: o k-fold usa o `val`, o LOPO usa pessoas de treino, e o teste confere que os conjuntos são disjuntos |
| CA4 | No LOPO, nenhuma pessoa aparece em treino e teste da mesma rodada, e as 82 pessoas são avaliadas exatamente uma vez (teste com FG-NET sintético) |
| CA5 | A mesma seed dá o mesmo melhor valor no Optuna (3 tentativas) e o mesmo resultado no Grid Search |
| CA6 | A seleção do R9 escolhe os 2 melhores não lineares e aplica o desempate certo (teste com resultados fabricados) |
| CA7 | O carregamento real (R1) recusa embeddings com dois hashes diferentes e `sample_id` em dois splits, e usa o cache na segunda leitura (Postgres descartável) |
| CA8 | Com os embeddings reais, os três experimentos rodam e a tabela do R11 é gerada (depende da 002 com dados reais) |
