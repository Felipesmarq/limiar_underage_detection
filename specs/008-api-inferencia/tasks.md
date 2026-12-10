# 008 — API de inferência: tarefas

Spec: [`spec.md`](spec.md) · Plano: [`plan.md`](plan.md)

- [x] **T01 — Dependências.** Fixar fastapi, uvicorn e httpx (para testes) no `pyproject.toml` e em `api/requirements.txt`.
- [x] **T02 — Schemas e inferência.** `api/schemas.py` e `api/inference.py`.
  *Pronto quando:* CA2 e CA3 passam com um champion falso.
- [x] **T03 — Champion.** `api/champion.py`.
  *Pronto quando:* o CA5 passa com MLflow em SQLite.
- [x] **T04 — Consultas.** `api/queries.py`.
  *Pronto quando:* o CA4 passa no Postgres descartável.
- [x] **T05 — App e contrato.** `api/app.py`.
  *Pronto quando:* o CA1 passa (rotas e respostas conferidas contra o `openapi.yaml`).
- [x] **T06 — Compose.** `api/Dockerfile` e o serviço `api`.
  *Pronto quando:* o CA6 passa e a T12 da spec 010 está marcada.
- [x] **T07 — Documentação.** README e diário de bordo.
