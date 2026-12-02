# 0010 — Migrações do banco com executor próprio em shell

Status: **aceita** (2026-12-02) · Data: 2026-11-26 · Relacionado: constituição Art. 3.3, specs/010, contracts/db/

## Contexto

O Art. 3.3 pede migração numerada a cada mudança no banco. Os scripts de `docker-entrypoint-initdb.d` do Postgres só rodam quando o volume está vazio. Do jeito que está, uma migração nova exige `docker compose down -v`, que apaga tudo: eventos, predições e embeddings extraídos, que levam horas para refazer.

## Decisão

Um serviço `db-migrate` de execução única, que usa a própria imagem do Postgres e um script `scripts/db/migrate.sh` de umas 50 linhas. O script:

- aplica, em ordem, os arquivos `contracts/db/NN_*.sql` (`NN ≥ 01`) que ainda não foram aplicados, cada um numa transação;
- registra nome e SHA-256 em `public.schema_migration`;
- falha se um arquivo já aplicado for editado.

O initdb fica só com `00_databases.sql`, que cria os bancos e não pode rodar dentro de transação. Os arquivos de migração não têm `BEGIN`/`COMMIT`, porque o executor abre a transação.

## Alternativas consideradas

- **Só o initdb + `down -v` a cada mudança** — zero código, mas perde os dados e não atende de verdade o Art. 3.3.
- **Alembic** — padrão em Python, mas pede um projeto SQLAlchemy só para isso. Os contratos deixariam de ser SQL puro lido direto do `contracts/`, ou ficariam duplicados.
- **Flyway / Liquibase** — maduros e com a mesma ideia de arquivos numerados e checksum, mas acrescentam uma imagem Java (~300 MB) ao compose por um ganho pequeno num projeto com poucas migrações.
- **Cada serviço aplica o schema ao subir** — ordem de subida frágil e condição de corrida entre serviços.

## Consequências

- `contracts/db/01_schema.sql` perde o `BEGIN;`/`COMMIT;`.
- Os serviços que usam o banco `limiar` dependem de `db-migrate` com `service_completed_successfully`.
- Comandos que não rodam em transação (`CREATE INDEX CONCURRENTLY`, `VACUUM`) não podem ir numa migração. Com o volume de dados do projeto, isso não faz falta.
- O script é código próprio, então precisa de teste. Os critérios CA-A3 a CA-A5 da spec 010 cobrem isso.
