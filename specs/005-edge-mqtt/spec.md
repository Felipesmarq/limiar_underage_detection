# 005 — Edge simulado: totens que publicam embeddings por MQTT

Status: **concluída** · Depende de: contracts/mqtt (v1), spec 001 (manifesto e split `stream`), spec 002 (`ImageEncoder`), spec 006 (validação reutilizada), spec 010 (compose), ADRs 0002 e 0009 · Consumida por: 006 (ingestor), 007, 009

## 1. Por quê

O projeto não tem hardware (Art. 1.3), então os totens de verificação são simulados. O edge-sim é o **único componente que vê imagens** (ADR 0002). Ele transforma cada foto em embedding e publica só o vetor e os metadados técnicos. É também a fonte da demonstração ao vivo: como sabe a idade real das imagens do split `stream`, o dashboard consegue medir recall e taxa de falso adulto em tempo real.

## 2. Histórias

- **H1 — Demonstração.** Quando eu subo o compose, N totens começam a publicar eventos num ritmo configurável, e o pipeline (ingestor → batch_inference → API → dashboard) tem dados reais para processar.
- **H2 — Monitoramento.** Quando um totem cai, o dashboard mostra que ele está offline: pela Last Will, numa queda abrupta, ou pelo status `offline` publicado no desligamento normal.
- **H3 — Privacidade.** Nenhum byte de imagem sai do edge-sim, e qualquer tentativa de incluir um seria rejeitada pelo ingestor.

## 3. Requisitos

### Totens e imagens

- **R1 — Um processo, N totens.** N totens rodam num único processo, com **um** encoder carregado e compartilhado e **um cliente MQTT por totem**, cada um com sua Last Will (contrato MQTT; orçamento de memória, Art. 1.4). N vem de `LIMIAR_EDGE_TOTEMS` (padrão 3).
- **R2 — Identidade.** `device_id` = `totem-01`, `totem-02`, …; `site_label` = "Totem simulado 01", ….
- **R3 — Imagens do split `stream`.** As imagens vêm do manifesto da spec 001 (`data/processed/manifest.csv`, `split = stream`), não do banco. Cada totem recebe uma fatia disjunta (rodízio sobre uma permutação com seed 42), e a percorre em ciclo.
- **R4 — Rosto.** Modo `precropped` (padrão): o recorte do UTKFace é usado como está, com `bbox_norm = [0, 0, 1, 1]` e `score = 1`, como no treino (spec 001, R5). Modo `yunet` (`LIMIAR_EDGE_DETECTOR=yunet`): detecta e recorta com o mesmo detector e a mesma margem do FG-NET (spec 001, R9). Imagem sem rosto conta como quadro descartado.

### Embedding e publicação

- **R5 — Backbone.** Usa o `ImageEncoder` da spec 002, com o backbone em `LIMIAR_EDGE_BACKBONE` (padrão `farl-vit-b16`) e o `weights_sha256` dos pesos carregados. Se `LIMIAR_API_URL` estiver definida e `GET /v1/model` responder, compara o backbone e o hash com os do champion e avisa no log se divergirem (ADR 0009). A API ainda não existe (spec 008), então a falta de resposta só gera um aviso.
- **R6 — Evento.** Publica em `limiar/v1/devices/{device_id}/embeddings`, QoS 1, sem retained. O payload segue `embedding_event.schema.json` v1.0: `event_id` UUID4, `captured_at` (momento de leitura da imagem), `published_at`, backbone, embedding L2-normalizado, rosto, `timing_ms` e `evaluation_label` (idade real, dataset e `sample_id`, que só existe porque o edge é simulado).
- **R7 — Autoverificação.** Antes de publicar, cada payload passa pela mesma validação do ingestor (spec 006). Um payload que falhar é um bug: o simulador registra o erro e encerra, em vez de publicar algo fora do contrato.
- **R8 — Ritmo.** Cada totem tenta `LIMIAR_EDGE_FPS` quadros por segundo (padrão 0,5). Se o encoder ficar para trás mais de um período, o quadro atrasado é **descartado** (`events_dropped`), como uma câmera real, em vez de acumular fila.

### Status

- **R9 — Status.** Ao conectar, cada totem publica `online` (retained, QoS 1) e depois um heartbeat a cada `LIMIAR_EDGE_HEARTBEAT_S` segundos (padrão 30), com `uptime_s`, `events_published`, `events_dropped` e `target_fps`.
- **R10 — Last Will.** Cada cliente registra a Last Will `offline` (retained, QoS 1) na conexão.
- **R11 — Desligamento normal.** No SIGTERM ou SIGINT, cada totem publica `offline` (retained) e desconecta. O processo sai com código 0.

### Operação

- **R12 — Configuração por ambiente,** com padrões do compose: `LIMIAR_MQTT_HOST`, `LIMIAR_MQTT_PORT`, `LIMIAR_DATA_DIR`, `LIMIAR_EDGE_THREADS` (padrão 2) e `LIMIAR_EDGE_MAX_EVENTS` (0 = sem limite; usado nos testes).
- **R13 — Compose (spec 010, T14).**
  - imagem própria com PyTorch CPU;
  - monta `./data` só para leitura;
  - `mem_limit: 1536m` (era `2g`; reduzido depois da medição da spec 010, T16, que deu pico de 821 MiB);
  - depende do `mosquitto` saudável;
  - healthcheck por arquivo de batimento, como o do ingestor.

## 4. Critérios de aceite

| ID | Critério |
|---|---|
| CA1 | As fatias dos totens são disjuntas, cobrem todo o split `stream` e são determinísticas |
| CA2 | Todo payload de evento e de status montado pelo simulador passa na validação do ingestor (com o `evaluation_label` da imagem) |
| CA3 | Com um Mosquitto descartável e um encoder falso, 2 totens publicam eventos válidos e status `online` retained, e o ritmo fica dentro de ±20% do configurado |
| CA4 | No SIGTERM, cada totem publica `offline` retained. Num SIGKILL, o broker publica a Last Will `offline` de cada totem |
| CA5 | De ponta a ponta com o ingestor (spec 006): os eventos do simulador aparecem em `raw.embedding_event` com `label_age` preenchido, e os devices aparecem em `raw.device` |
| CA6 | No compose, com o FaRL real, `edge-sim` fica `healthy`, os eventos chegam ao banco pelo ingestor e o container usa menos de 2 GB |
