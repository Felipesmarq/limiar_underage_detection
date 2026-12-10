# 007 — Pipeline no Airflow: tarefas

Spec: [`spec.md`](spec.md) · Plano: [`plan.md`](plan.md)

- [x] **T01 — Inferência em lote.** `pipeline/batch_inference.py`.
  *Pronto quando:* o CA2 passa.
- [x] **T02 — Promoção.** `pipeline/promote.py`.
  *Pronto quando:* o CA3 passa.
- [x] **T03 — Etapas do treino.** `pipeline/train_steps.py`.
  *Pronto quando:* o CA4 passa.
- [x] **T04 — DAGs.** `dags/limiar_dags.py`.
  *Pronto quando:* o CA1 passa na imagem.
- [x] **T05 — Imagem e compose.** `infra/airflow/` e os serviços.
  *Pronto quando:* o CA5 passa e a T13 da spec 010 está marcada.
- [x] **T06 — Documentação.** README e diário de bordo.
