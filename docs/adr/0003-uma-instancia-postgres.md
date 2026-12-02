# 0003 — Uma instância Postgres para app, Airflow e MLflow

Status: aceita · Data: 2026-11-26 · Relacionado: contracts/db/00_databases.sql, plan 000 §3

## Contexto

O orçamento de memória do compose é de 8 GB (Art. 1.4). Airflow e MLflow precisam de um banco de metadados, e a aplicação precisa do seu.

## Decisão

Uma instância PostgreSQL 16 com três bancos: `limiar` (aplicação), `airflow` e `mlflow`. Os dois últimos são criados por `00_databases.sql`.

## Alternativas consideradas

- **Três instâncias** — isolamento total, mas cerca de 2× a memória e mais serviços no compose.
- **SQLite para Airflow e MLflow** — mais leve, mas o Airflow não recomenda SQLite fora de testes, e a aplicação já precisa do Postgres (arrays para embeddings). O Postgres existiria de qualquer jeito.

## Consequências

- Economia de algumas centenas de MB.
- Uma queda do Postgres derruba os três ao mesmo tempo. Aceitável num ambiente local.
- Os bancos ficam separados, então um `DROP` em um não afeta os outros.
