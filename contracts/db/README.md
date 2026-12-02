# Contrato do banco (`contracts/db/`)

Fonte da verdade do schema do Postgres (constituição, Art. 3). Os arquivos daqui são SQL puro, lidos direto pelos containers. Nada é copiado nem gerado a partir deles.

| Arquivo | Quem aplica | Quando |
|---|---|---|
| `00_databases.sql` | initdb do container `postgres` (`/docker-entrypoint-initdb.d/`) | Só no primeiro `up`, com o volume `pgdata` vazio. Cria os bancos `airflow` e `mlflow` (ADR 0003). O banco `limiar` vem de `POSTGRES_DB` |
| `01_schema.sql`, `02_…`, … | serviço `db-migrate` (`scripts/db/migrate.sh`) | A cada `docker compose up`. Aplica só os arquivos que ainda não foram aplicados (ADR 0010) |

## Como o `db-migrate` funciona

1. Pega um advisory lock, para só uma execução por vez mexer no banco.
2. Cria `public.schema_migration (filename, sha256, applied_at)` se ela ainda não existir.
3. Lista `NN_*.sql` com `NN ≥ 01`, em ordem numérica. Falha se dois arquivos tiverem o mesmo número.
4. Confere o SHA-256 de todos os arquivos já aplicados. Se algum foi editado, sai com código 1 e a mensagem `migração <arquivo> foi alterada depois de aplicada; crie uma nova migração`, sem aplicar nada.
5. Roda cada arquivo novo numa transação (`BEGIN; <arquivo>; INSERT INTO public.schema_migration …; COMMIT;`). Se der erro, nada daquele arquivo fica aplicado e o `up` falha.
6. Imprime `aplicadas: N, já aplicadas: M`.

Os serviços que usam o banco `limiar` declaram `depends_on: db-migrate: { condition: service_completed_successfully }`, então não sobem com o banco desatualizado.

## Regras para escrever uma migração

1. **Nome:** `NN_descricao_curta.sql`, com `NN` = próximo número livre, dois dígitos (`02_`, `03_`, …). Só letras, números, `_`, `-` e `.`.
2. **Sem `BEGIN`/`COMMIT`/`ROLLBACK`.** O executor já abre a transação. Um arquivo com `BEGIN;`, `COMMIT;` ou `ROLLBACK;` numa linha é rejeitado antes de tocar no banco.
3. **Nada que não rode dentro de transação:** `CREATE DATABASE`, `CREATE INDEX CONCURRENTLY`, `VACUUM`, `ALTER SYSTEM`. Com o volume de dados do projeto, um índice normal resolve.
4. **Arquivo aplicado não se edita** (Art. 3.3). Qualquer correção, inclusive de comentário, vira uma migração nova. Editar muda o SHA-256 e o `db-migrate` para.
5. **Mudança que quebra compatibilidade** ganha número novo e entrada no [`../CHANGELOG.md`](../CHANGELOG.md), com o impacto em cada componente.
6. **Teste antes de abrir o PR:** `scripts/smoke/010_fase_a.sh` aplica todas as migrações num banco limpo, num projeto compose isolado.

## Dúvidas comuns

- **Mudei `00_databases.sql`. Por que não aplicou?** O initdb só roda com o volume vazio. Em desenvolvimento, `docker compose down -v` recria tudo, **apagando os dados**. Para um banco novo sem perder dados, crie o banco à mão e registre o comando aqui.
- **O `up` falhou com "foi alterada depois de aplicada".** Desfaça a edição (`git checkout contracts/db/<arquivo>`) e ponha a mudança numa migração nova.
- **Quero ver o que foi aplicado:** `docker compose exec postgres psql -U limiar -d limiar -c "TABLE public.schema_migration"`.
