# 003 — Modelagem clássica: tarefas

Spec: [`spec.md`](spec.md) · Plano: [`plan.md`](plan.md)

As tarefas T01–T07 rodam com dados sintéticos ou com o Postgres descartável. A T08 precisa dos embeddings reais (spec 002, T07).

- [x] **T01 — Carregador real.** `data/embeddings.py` (R1; também a T11 da spec 004).
  *Pronto quando:* o CA7 passa no Postgres descartável.

- [x] **T02 — Modelos.** `classic/models.py` com a fábrica de pipelines, os padrões, os espaços e a grade do KNN.
  *Pronto quando:* toda família monta um pipeline nas duas tarefas, e os espaços e a grade batem com o plan.

- [x] **T03 — Protocolos.** `classic/validation.py` com holdout, k-fold e LOPO.
  *Pronto quando:* CA2, CA3 e CA4 passam.

- [x] **T04 — Seleção.** `classic/selection.py`.
  *Pronto quando:* o CA6 passa.

- [x] **T05 — Busca.** `classic/search.py` com Optuna e Grid Search.
  *Pronto quando:* o CA5 passa.

- [x] **T06 — CLI e MLflow.** `classic/run.py` e `classic/report.py`.
  *Pronto quando:* o CA1 passa com dados sintéticos num MLflow SQLite temporário.

- [x] **T07 — Documentação.** README (como rodar) e diário de bordo.
  *Pronto quando:* os comandos do README funcionam como escritos.

- [ ] **T08 — Dados reais.** Rodar 01, 02 e 03 com os embeddings FaRL reais.
  *Pronto quando:* o CA8 está cumprido e o tempo medido está no diário.
