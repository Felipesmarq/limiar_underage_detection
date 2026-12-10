# Spec 003 — comparação dos modelos clássicos

Gerado a partir do MLflow (dados: **reais**). Cada número tem o `run_id` do run de origem (Art. 6.3).

## Tarefa `idade` — métrica principal: MAE

| Modelo | Origem | k-fold (média ± dp) | Teste UTKFace | FG-NET (protocolo A) | LOPO FG-NET (B) | run_id |
|---|---|---|---|---|---|---|
| linear | baseline | 5.368 ± 0.057 | 5.327 | — | — | `8d744a27` |
| adaboost | padrao | 9.387 ± 0.402 | — | — | — | `7afa7500` |
| arvore | padrao | 7.519 ± 0.161 | — | — | — | `a3116d17` |
| floresta | padrao | 5.852 ± 0.038 | — | — | — | `98edc353` |
| knn | padrao | 5.070 ± 0.040 | — | — | — | `b95351f2` |
| linear | padrao | 5.368 ± 0.057 | — | — | — | `ee95bee5` |
| mlp | padrao | 6.536 ± 0.275 | — | — | — | `28432402` |
| knn | final (otimizado: grid) | 5.007 | 4.853 | 6.581 | 3.243 | `016b0451` |

## Tarefa `menor18` — métrica principal: F2@recall 0,99

| Modelo | Origem | k-fold (média ± dp) | Teste UTKFace | FG-NET (protocolo A) | LOPO FG-NET (B) | run_id |
|---|---|---|---|---|---|---|
| linear | baseline | 0.850 ± 0.017 | 0.860 | — | — | `e4084975` |
| adaboost | padrao | 0.619 ± 0.076 | — | — | — | `ed4fec9e` |
| arvore | padrao | 0.520 ± 0.003 | — | — | — | `5b9b0d23` |
| floresta | padrao | 0.756 ± 0.027 | — | — | — | `0f810522` |
| knn | padrao | 0.520 ± 0.003 | — | — | — | `e0fe6d34` |
| linear | padrao | 0.850 ± 0.017 | — | — | — | `7dfd8b13` |
| mlp | padrao | 0.826 ± 0.015 | — | — | — | `3a732297` |
| mlp | final (otimizado: optuna) | 0.856 | 0.860 | 0.941 | 0.940 | `e4f987d6` |

