# 0009 — Filtro por champion e falhas por evento no batch_inference

Status: aceita · Data: 2026-11-26 · Relacionado: ADR 0004, contracts/db/01_schema.sql, contracts/api/openapi.yaml

## Contexto

Na versão original dos contratos:

- `ml.v_pending_event` listava qualquer evento sem predição, de qualquer backbone;
- a API rejeita o lote inteiro (409 ou 422) se um item for inválido;
- a API só recebia o nome do backbone, sem o hash dos pesos.

Bastava um evento incompatível (por exemplo, FaRL depois que o champion passou a ser CLIP) para todo lote seguinte falhar do mesmo jeito, a cada minuto, para sempre. E a promessa do Art. 7.3 (rejeitar pesos diferentes) não tinha como ser cumprida pela API.

## Decisão

1. **`weights_sha256` é obrigatório** em `PredictRequest`, `PredictBatchItem` e `ModelRef`. A API responde 409 se o backbone ou o hash não forem os do champion.
2. **A DAG filtra antes de enviar**: lê `backbone` e `weights_sha256` em `GET /v1/model` e só busca pendentes desse par. Eventos de outro backbone ficam pendentes e aparecem no dashboard como "sem modelo compatível".
3. **422 aponta os culpados**: o `Problem` ganha a extensão `invalid_items` (índice, `event_id`, motivo). A DAG grava esses eventos em `ml.prediction_failure`, marca o lote como `failed` e reenvia o resto no próximo ciclo.
4. **`ml.v_pending_event` exclui eventos com falha registrada.** Falhas transitórias (503, timeout) não são gravadas, então o evento continua pendente.

## Alternativas consideradas

- **API aceita o lote parcialmente** (200 com erros por item) — muda a semântica do endpoint e complica a resposta.
- **Em caso de 422, a DAG reenvia item por item** para achar o culpado — funciona sem mudar o contrato, mas faz até 256 chamadas por lote ruim.
- **`weights_sha256` opcional** — compatível, mas deixa o cliente pular a checagem do Art. 7.3. Como nada foi implementado ainda, torná-lo obrigatório não quebra ninguém.

## Consequências

- Nova tabela `ml.prediction_failure` e novo índice em `raw.embedding_event (backbone, backbone_weights_sha256, received_at)`.
- O `edge-sim` precisa ser configurado com o backbone do champion. Na partida, ele pode consultar `GET /v1/model` e avisar se houver divergência.
- O dashboard ganha dois números novos: eventos sem modelo compatível e eventos com falha de predição.
