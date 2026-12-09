# 006 — Ingestão: plano

Status: **aprovada** · Spec: [`spec.md`](spec.md)

## 1. Arquivos

| Arquivo | Responsabilidade |
|---|---|
| `src/limiar/ingestor/validation.py` | Regras R4–R7. Funções puras: `(tópico, bytes) → EmbeddingEvent | DeviceStatus | Rejection` |
| `src/limiar/ingestor/store.py` | Gravação R8–R12 com psycopg 3: `save_event`, `save_status`, `save_rejection` e contadores |
| `src/limiar/ingestor/service.py` | Cliente paho-mqtt 2.x (MQTT 5, sessão persistente, ack manual), batimento, log periódico, sinais |
| `src/limiar/ingestor/__main__.py` | `python -m limiar.ingestor` |
| `ingestor/Dockerfile`, `ingestor/requirements.txt` | Imagem `python:3.11.18-slim` com paho-mqtt, jsonschema, rfc3339-validator e psycopg; copia só `src/limiar/__init__.py`, `settings.py` e `ingestor/` |
| `docker-compose.yml` | Serviço `ingestor` (R16) |
| `tests/unit/test_ingestor_validation.py`, `tests/db/test_ingestor_store.py`, `tests/integration/test_ingestor_mqtt.py` | CA1–CA5 |

## 2. Decisões

- **Ordem das regras:** formato do tópico (que escolhe o schema) → parse → schema → `device_id` do tópico × payload → embedding. A primeira que falha define o motivo.
- **Validação reutilizável:** a validação é pura e não depende de MQTT nem de banco. A API (spec 008) e o edge-sim (spec 005) podem usá-la para validar os próprios payloads.
- **Os schemas são lidos de `contracts/mqtt/`**, nunca copiados para o código. No container, a pasta é montada read-only, e `LIMIAR_CONTRACTS_DIR` aponta para ela.
- **Ack manual:** o paho 2.x com `manual_ack=True` só confirma ao broker depois do `commit`. Se o banco cair, o ingestor encerra o loop e sai com código 3. O broker guarda o que ficou sem ack na sessão persistente e reentrega quando ele volta.
- **`last_status_at` = `received_at` do status novo:** o `sent_at` da Last Will é o horário da conexão (contrato MQTT). "Novo" é o que o `INSERT … ON CONFLICT DO NOTHING RETURNING` de fato inseriu.
- **Fila do broker:** o Mosquitto guarda até 1.000 mensagens por sessão desconectada (padrão). Com 3 totens a 1 evento/s, isso cobre ~5 min de ingestor fora. Aumentar exigiria mais memória que os 64 MB do serviço (plan 010, §5). Fica registrado como limite.
- **Imagem sem PyTorch:** o pacote `limiar` não importa nada pesado no `__init__`. A imagem copia só os módulos do ingestor, e a regra é verificada pelo CA7.

## 3. Testes de ponta a ponta

Uma fixture sobe um `eclipse-mosquitto:2.1.4-alpine` descartável (a mesma tag do compose), com persistência e acesso anônimo, numa porta livre em `127.0.0.1`. Ela usa o Postgres descartável da fixture `clean_db`. O ingestor roda numa thread do próprio teste, e o teste publica com o paho.
