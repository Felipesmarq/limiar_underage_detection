# 005 — Edge simulado: tarefas

Spec: [`spec.md`](spec.md) · Plano: [`plan.md`](plan.md)

- [x] **T01 — Imagens e fatias.** `edge/frames.py`.
  *Pronto quando:* o CA1 passa.
- [x] **T02 — Payloads.** `edge/payloads.py`.
  *Pronto quando:* o CA2 passa.
- [x] **T03 — Totem e simulador.** `edge/totem.py`, `edge/simulator.py` e `__main__.py`.
  *Pronto quando:* CA3 e CA4 passam com o Mosquitto descartável.
- [x] **T04 — Ponta a ponta com o ingestor.**
  *Pronto quando:* o CA5 passa.
- [x] **T05 — Compose.** `embedded/Dockerfile`, `requirements.txt` e o serviço `edge-sim`.
  *Pronto quando:* o CA6 passa e a T14 da spec 010 está marcada.
- [x] **T06 — Documentação.** README, plan 000 e diário de bordo.
