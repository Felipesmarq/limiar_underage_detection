# 006 — Ingestão: MQTT → Postgres

Status: **concluída** · Depende de: contracts/mqtt (v1), contracts/db (`raw.*`), spec 010 (compose), constituição Art. 2 e 3 · Consumida por: 007 (`batch_inference` lê `ml.v_pending_event`), 008 (`/v1/devices`, `/v1/metrics/live`), 009 (dashboard)

## 1. Por quê

O ingestor separa o transporte da persistência (plan 000, §2). Ele é a fronteira que garante, no caminho em tempo real, que:

- só entra no banco o que segue o contrato MQTT (Art. 3);
- nenhuma imagem passa (Art. 2): o payload não tem campo de imagem e `additionalProperties: false` rejeita qualquer tentativa de incluir um;
- uma reentrega do QoS 1 não duplica dados;
- uma mensagem ruim não derruba o serviço e fica registrada como rejeição.

## 2. Histórias

- **H1 — Pipeline.** Os eventos dos totens aparecem em `raw.embedding_event` em menos de 2 s depois de publicados, prontos para a `batch_inference`.
- **H2 — Dashboard.** Eu vejo quais totens estão online e offline (`raw.device`) e a taxa de mensagens rejeitadas, com o motivo de cada uma.
- **H3 — Operação.** Se o ingestor reiniciar, as mensagens publicadas enquanto ele estava fora chegam quando ele volta (sessão persistente), sem duplicar nada.

## 3. Requisitos

### Assinatura (contracts/mqtt/README.md)

- **R1.** Assina `limiar/v1/devices/+/embeddings` e `limiar/v1/devices/+/status` com QoS 1.
- **R2 — Sessão persistente.** MQTT 5, `client_id` fixo (`limiar-ingestor`), `clean_start=False`, `session_expiry_interval` de 1 h. O ack é **manual**, dado só depois do commit no banco (at-least-once até o banco).
- **R3 — Falha de banco.** Se o banco falhar, a mensagem não recebe ack. O processo sai com código ≠ 0, o compose o reinicia e o broker reentrega o que ficou sem ack (*crash-only*). Uma mensagem inválida é o caso oposto: vai para `raw.rejected_message`, recebe ack e o serviço continua.

### Validação (regras do contrato, nesta ordem)

- **R4 — Parse.** JSON em UTF-8, recusando `NaN` e `±Infinity` (`parse_constant`). JSON malformado ou UTF-8 inválido → motivo `json`. `NaN`/`±Infinity` → motivo `schema`, como manda o contrato MQTT.
- **R5 — Schema.** JSON Schema 2020-12 com `format_checker`, e `rfc3339-validator` instalado, para validar `uuid` e `date-time`. Falha → motivo `schema`, com o primeiro erro no `detail`.
- **R6 — Tópico.** O tópico precisa seguir `limiar/v1/devices/{device_id}/{embeddings|status}`; caso contrário, motivo `topico`. O formato do tópico é conferido antes do parse, porque é ele que define qual schema usar. O `device_id` do tópico precisa ser igual ao do payload; caso contrário, `device_id_mismatch`.
- **R7 — Embedding.** `len(embedding) == embedding_dim` (`embedding_len`) e |‖e‖₂ − 1| < 1e-3 (`not_normalized`).
- **R8 — Rejeição.** Grava em `raw.rejected_message` o tópico, o motivo, o detalhe, o tamanho e os primeiros 2 KB do payload. Bytes que não são UTF-8 válido são substituídos.

### Persistência (contracts/db, `raw.*`)

- **R9 — Device antes de tudo.** Toda mensagem válida faz upsert de `raw.device`. Um embedding pode chegar antes do primeiro status.
- **R10 — Evento.** `INSERT … ON CONFLICT (event_id) DO NOTHING`. Um `event_id` repetido é descartado em silêncio e só entra na contagem de duplicados.
- **R11 — Status.** `INSERT … ON CONFLICT (device_id, sent_at, status) DO NOTHING`. Só um status **novo** (que não é a reentrega de um retained) atualiza `raw.device.last_status` e `last_status_at`, e `last_status_at` recebe o `received_at`. Motivo: o `sent_at` da Last Will é o horário da conexão, não o da queda (contrato MQTT). Um `site_label` presente também atualiza o device.
- **R12 — Transação.** Cada mensagem é gravada numa transação. Nada fica pela metade.

### Operação

- **R13 — Configuração por ambiente,** com padrões que batem com o compose: `LIMIAR_MQTT_HOST` (`mosquitto`), `LIMIAR_MQTT_PORT` (`1883`) e `LIMIAR_DATABASE_URL`.
- **R14 — Saúde.** O ingestor toca um arquivo de batimento (`/tmp/ingestor.alive`) a cada 10 s enquanto está conectado ao broker e ao banco. O healthcheck do compose falha se o arquivo tiver mais de 60 s.
- **R15 — Log.** A cada 60 s, uma linha com as contagens de aceitos, duplicados e rejeitados por motivo. Nunca registra o conteúdo do embedding.
- **R16 — Compose (spec 010, T11).**
  - imagem própria, só com as dependências do ingestor, sem PyTorch;
  - depende de `db-migrate` (`service_completed_successfully`) e de `mosquitto` (`service_healthy`);
  - `mem_limit: 256m` e `restart: unless-stopped`;
  - os schemas vêm de `contracts/mqtt/`, montados como read-only.

## 4. Critérios de aceite

| ID | Critério |
|---|---|
| CA1 | Os exemplos do contrato: `embedding_event.valid.json` é aceito; `embedding_event.invalid_image_field.json` é rejeitado com `schema`; os dois exemplos de status são aceitos |
| CA2 | Cada motivo de rejeição (`json`, `schema`, `topico`, `device_id_mismatch`, `embedding_len`, `not_normalized`) é exercitado por um teste, inclusive `NaN` no embedding, `captured_at` com data inválida e `event_id` que não é UUID |
| CA3 | No banco: o mesmo evento duas vezes gera 1 linha e conta 1 duplicado; um embedding sem status prévio cria o device; o mesmo status retained duas vezes gera 1 linha e não muda `last_status_at`; um offline (LWT) depois de online deixa o device `offline`, mesmo com `sent_at` mais antigo |
| CA4 | De ponta a ponta com um Mosquitto descartável: publicar 1 evento, 1 status e 1 mensagem inválida resulta nas linhas certas em `raw.*` em até 5 s |
| CA5 | Sessão persistente: com o ingestor parado, um evento publicado com QoS 1 chega ao banco quando ele volta |
| CA6 | No compose, `docker compose up -d ingestor` fica `healthy`, e o exemplo válido publicado com `mosquitto_pub` aparece em `raw.embedding_event` |
| CA7 | A imagem do ingestor não contém `torch` e roda em menos de 256 MB |
