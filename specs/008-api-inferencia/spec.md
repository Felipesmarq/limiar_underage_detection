# 008 — API de inferência e consulta

Status: **concluída** · Depende de: contracts/api/openapi.yaml (v1.0.0), contracts/db, spec 004 (modelo pyfunc com metadados), ADRs 0006 e 0009, constituição Art. 2, 3 e 6.4 · Consumida por: 007 (`batch_inference`), 005 (checagem do champion), 009 (dashboard)

## 1. Por quê

A API é a única porta para o modelo em produção e para as métricas ao vivo. Ela serve **sempre** o modelo com o alias `champion` no Model Registry (Art. 6.4). Não recebe imagens, só embeddings (Art. 2), e segue o contrato OpenAPI, que é a fonte da verdade (Art. 3).

## 2. Histórias

- **H1 — Inferência em lote.** A DAG `batch_inference` (spec 007) envia até 256 eventos e recebe as predições na mesma ordem. Um evento inválido volta apontado em `invalid_items`, para ser marcado como falha (ADR 0009).
- **H2 — Inferência avulsa.** Um cliente envia um embedding e recebe a idade estimada e a decisão de cada cabeça no ponto de operação com recall 0,99 (ADR 0006).
- **H3 — Dashboard.** O dashboard (spec 009) consulta as predições, as métricas ao vivo (recall, taxa de falso adulto, F2 e MAE dos eventos rotulados) e o estado dos totens.
- **H4 — Troca de champion.** Quando a spec 007 promove um modelo novo, a API passa a servi-lo sem reiniciar.

## 3. Requisitos

### Modelo

- **R1 — Champion.** Carrega `models:/limiar-multitask@champion` do MLflow (`MLFLOW_TRACKING_URI`). Os metadados (`limiar_model.json`, spec 004, R17) dão o backbone, o `weights_sha256`, o `embedding_dim`, as cabeças com os `operating_threshold` e as métricas de validação.
- **R2 — Sem champion.** `/v1/model`, `/v1/predict` e `/v1/predict/batch` respondem **503** (`Problem`), e `/v1/health` responde 200 com `status: degraded` e `model_loaded: false`.
- **R3 — Troca sem reinício.** A cada `LIMIAR_API_MODEL_REFRESH_S` segundos (padrão 60), a API confere a versão do alias. Se mudou, carrega a nova e só então troca, sem nunca ficar sem modelo no meio da troca.

### Inferência (contrato: `PredictRequest`, `PredictBatchRequest`)

- **R4 — Validação, na ordem:**
  1. schema do pedido, com `additionalProperties: false`;
  2. backbone e `weights_sha256` iguais aos do champion; se não, **409**;
  3. `len(embedding) == embedding_dim == embedding_dim do champion`; se não, **422**, motivo `embedding_len`;
  4. |‖e‖₂ − 1| < 1e-3, a mesma tolerância do contrato MQTT; se não, **422**, motivo `not_normalized`.
- **R5 — Lote.** De 1 a 256 itens, todos do mesmo backbone e dos mesmos pesos do champion; se algum divergir, **409**. Se algum item for inválido, o lote inteiro é rejeitado com **422**, e o `Problem` lista em `invalid_items` cada item culpado: índice, `event_id` e motivo (`embedding_len`, `not_normalized` ou `schema`) (ADR 0009). As predições voltam na mesma ordem dos itens.
- **R6 — Resposta.**
  - `predicted_age`;
  - `heads`, cada uma com `threshold_age`, `probability` = P(idade < T), `operating_threshold` e `is_minor`;
  - `model` (`ModelRef`) e `latency_ms`.

  `is_minor = probability >= operating_threshold`, comparando em float32, a mesma regra da restrição `ck_is_minor_consistent` do banco.

### Erros

- **R7.** Todo erro sai como `application/problem+json` (RFC 9457), com `title`, `status` e `detail`, **inclusive os 422 de validação**, que o FastAPI por padrão devolveria em outro formato (contrato, descrição).

### Consulta (contracts/db)

- **R8 — `GET /v1/predictions`.**
  - Lê `ml.prediction` com `ml.prediction_head` e `raw.embedding_event`, da mais recente para a mais antiga.
  - Filtros: `device_id`, `since`, `until` e `limit` (de 1 a 1.000, padrão 100).
  - `only_minor=true` com `threshold_age` filtra pela decisão daquela cabeça. Sem `threshold_age`, fica com as predições em que **alguma** cabeça decidiu "menor".
  - `label_age` vem do evento (simulação).
- **R9 — `GET /v1/metrics/live`.** `window_minutes` de 1 a 1.440 (padrão 60).
  - **Operação:** eventos aceitos (`raw.embedding_event`), rejeitados (`raw.rejected_message`), predições, eventos rotulados, eventos por minuto e latência p50/p95 do recebimento à predição.
  - **Qualidade,** só das predições do **champion atual** (nome e versão), para não misturar modelos quando o champion muda (contrato): MAE e, por cabeça, `n_minor_true`, `n_adult_true`, recall, taxa de falso adulto, precisão e F2, a partir de `ml.v_labeled_head_outcome`. Métricas sem denominador saem `null`.
  - Os totens, com os eventos na janela.
- **R10 — `GET /v1/devices`.** `raw.device` com o último status (`unknown` quando nunca chegou status) e o horário do último evento.
- **R11 — `GET /v1/health`.** Sempre 200. `status` é `ok` só com banco e modelo; senão, `degraded`. `db` é `ok` ou `error`.

### Operação

- **R12 — Configuração por ambiente:** `MLFLOW_TRACKING_URI`, `LIMIAR_DATABASE_URL`, `LIMIAR_API_MODEL_NAME` (padrão `limiar-multitask`) e `LIMIAR_API_MODEL_REFRESH_S`.
- **R13 — Compose (spec 010, T12).**
  - imagem própria com PyTorch CPU e `mlflow-skinny`, sem o backbone, porque a API só roda o MLP;
  - porta `127.0.0.1:${LIMIAR_API_PORT:-8000}`;
  - `mem_limit: 768m`;
  - healthcheck em `/v1/health`;
  - depende do `db-migrate` concluído e do `mlflow` saudável.

## 4. Critérios de aceite

| ID | Critério |
|---|---|
| CA1 | As rotas e os métodos da aplicação são exatamente os do `openapi.yaml`, e toda resposta dos testes (sucesso e erro) valida contra o schema do contrato para aquele código de status |
| CA2 | Inferência com um champion de teste: a predição avulsa e a em lote dão o mesmo resultado do modelo carregado direto pelo MLflow; `is_minor` segue a regra em float32 |
| CA3 | Erros: 409 (backbone e hash), 422 (`embedding_len`, `not_normalized`, campo a mais e lote com `invalid_items` nos índices certos), 503 sem champion, todos em `application/problem+json` |
| CA4 | Consultas com linhas semeadas no Postgres descartável: filtros de `/v1/predictions`, métricas de `/v1/metrics/live` conferidas à mão (recall, taxa de falso adulto, F2, MAE, p50/p95) e `/v1/devices` com `unknown` |
| CA5 | Troca de champion: mudar o alias para outra versão faz a API servir a nova depois do refresh, sem reiniciar |
| CA6 | No compose, `api` fica `healthy`. Sem champion, `/v1/health` diz `degraded` e `/v1/predict` dá 503 |
