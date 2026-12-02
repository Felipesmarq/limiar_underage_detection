# Changelog dos contratos

Toda mudança em `contracts/` entra aqui. Enquanto nenhum componente estiver implementado, os contratos estão em **pré-release** e podem mudar sem incrementar versão. Depois do primeiro componente implementado, vale o Art. 3.3 da constituição.

## 2026-12-02 — migrações pelo `db-migrate` (spec 010, ADR 0010)

### DB (`db/`)

- **`01_schema.sql` sem `BEGIN;`/`COMMIT;`**: o executor `scripts/db/migrate.sh` abre a transação de cada arquivo. O schema não mudou. Entrou só um comentário no cabeçalho explicando isso.
- **`01_schema.sql` deixa de ir para o initdb.** Só `00_databases.sql` fica em `/docker-entrypoint-initdb.d/`. O `01_schema.sql` e as próximas migrações são aplicados pelo serviço `db-migrate` a cada `up` e registrados em `public.schema_migration` (nome, SHA-256, data).
- **Novo `db/README.md`** com as regras para escrever migrações: numeração, sem `BEGIN`/`COMMIT`, nada fora de transação, arquivo aplicado não se edita.
- A tabela `public.schema_migration` pertence ao executor, não ao contrato da aplicação. Nenhum componente deve ler ou gravar nela.

## 2026-11-26 — revisão pré-release da v1

### DB (`db/01_schema.sql`)

- **Nova tabela `ml.prediction_failure`**: eventos rejeitados individualmente pela API saem da fila de pendentes. Assim um evento ruim não trava os lotes seguintes (ADR 0009).
- **`ml.v_pending_event`** passa a excluir eventos com falha registrada. Comentário documenta que a DAG filtra por backbone e hash do champion.
- **Novo índice** `ix_event_backbone_received` em `raw.embedding_event (backbone, backbone_weights_sha256, received_at)`.
- **`raw.device_status`** ganha `UNIQUE (device_id, sent_at, status)`, porque o status retained é reentregue a cada reconexão do ingestor.
- Comentários novos: upsert de `raw.device` em toda mensagem; arredondamento para float32 antes de calcular `is_minor`.

### API (`api/openapi.yaml`)

- **`weights_sha256` obrigatório** em `PredictRequest`, `PredictBatchItem` e `ModelRef`. A API responde 409 também quando o hash diverge (Art. 7.3, ADR 0009).
- **`Problem.invalid_items`** (extensão RFC 9457): em 422 de `/v1/predict/batch`, lista índice, `event_id` e motivo de cada item inválido.
- Descrição: todo erro em `application/problem+json`, inclusive os 422 de validação.
- `/v1/metrics/live`: as métricas de qualidade usam só predições do champion atual.

### MQTT (`mqtt/`)

- README: regra 5 (rejeitar `NaN`/`Infinity`), comportamento da Last Will e do desligamento normal, N totens num só processo e uma seção de armadilhas de implementação (`format_checker`, sessão persistente, retained, upsert do device).
- `embedding_event.schema.json`: só a descrição de `weights_sha256` mudou. Payload inalterado, `schema_version` continua `1.0`.
