# 006 — Ingestão: tarefas

Spec: [`spec.md`](spec.md) · Plano: [`plan.md`](plan.md)

- [x] **T01 — Dependências.** Fixar paho-mqtt, jsonschema e rfc3339-validator no `pyproject.toml` e em `ingestor/requirements.txt`.
  *Pronto quando:* `import paho.mqtt, jsonschema, rfc3339_validator` funciona no venv.

- [x] **T02 — Validação.** `ingestor/validation.py`.
  *Pronto quando:* CA1 e CA2 passam.

- [x] **T03 — Gravação.** `ingestor/store.py`.
  *Pronto quando:* o CA3 passa no Postgres descartável.

- [x] **T04 — Serviço MQTT.** `ingestor/service.py` e `__main__.py`.
  *Pronto quando:* CA4 e CA5 passam com o Mosquitto descartável.

- [x] **T05 — Compose.** `ingestor/Dockerfile`, `requirements.txt` e o serviço no `docker-compose.yml`.
  *Pronto quando:* CA6 e CA7 passam e a T11 da spec 010 está marcada.

- [x] **T06 — Documentação.** README e diário de bordo.
