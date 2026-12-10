# 010 — Conteinerização: tarefas

Spec: [`spec.md`](spec.md) · Plano: [`plan.md`](plan.md)

Ordem de execução de cima para baixo. Cada tarefa é pequena o bastante para um commit. Pré-requisito: ADR 0010 aceito (aceito em 2026-12-02).

## Fase A — esqueleto

- [x] **T01 — Fixar versões.** Consultar a versão estável mais recente de cada componente da tabela do plan, seção 6, e preenchê-la com a data da consulta.
  *Pronto quando:* a tabela não tem nenhum "_a preencher_" e toda versão tem patch.

- [x] **T02 — Arquivos de base.** Criar `.gitattributes` (LF), `.env.example` (todas as variáveis do plan, com padrão e comentário) e as pastas `infra/` e `scripts/`.
  *Pronto quando:* `git ls-files --eol` mostra `i/lf` para `*.sh`, `*.conf` e `*.sql`, e o `.env.example` lista todas as variáveis usadas no `docker-compose.yml`.

- [x] **T03 — Ajustar o contrato do banco.** Tirar `BEGIN;`/`COMMIT;` de `contracts/db/01_schema.sql`. Criar `contracts/db/README.md` com as regras de migração (plan, seção 4) e registrar no `contracts/CHANGELOG.md`.
  *Pronto quando:* `01_schema.sql` não tem `BEGIN`/`COMMIT` e o README existe.

- [x] **T04 — Serviço `postgres`.** Imagem fixada, só `00_databases.sql` no initdb, volume `pgdata`, healthcheck por TCP, porta `127.0.0.1:${LIMIAR_PG_PORT:-5432}`, `mem_limit: 512m`.
  *Pronto quando:* `docker compose up -d --wait postgres` fica `healthy` e `\l` mostra `limiar`, `airflow` e `mlflow`.

- [x] **T05 — Executor de migrações.** Escrever `scripts/db/migrate.sh` e o serviço `db-migrate` (plan, seção 4).
  *Pronto quando:* num volume limpo ele aplica `01_schema.sql` (10 tabelas, 2 views); rodado de novo, diz "aplicadas: 0"; com o arquivo editado numa cópia, sai com código 1 citando o arquivo.

- [x] **T06 — Serviço `mosquitto`.** `infra/mosquitto/mosquitto.conf`, volume `mosquitto-data`, healthcheck, porta `127.0.0.1:${LIMIAR_MQTT_PORT:-1883}`, `mem_limit: 64m`.
  *Pronto quando:* uma mensagem retained publicada de um container chega a um `mosquitto_sub` iniciado depois, inclusive após `docker compose restart mosquitto`.

- [x] **T07 — Serviço `mlflow`.** `infra/mlflow/Dockerfile` e `requirements.txt`, comando com `--serve-artifacts`, `user:` configurável, bind `./mlruns`, healthcheck `/health`, porta `127.0.0.1:${LIMIAR_MLFLOW_PORT:-5000}`, `mem_limit: 512m`. Verificar no `mlflow server --help` da versão fixada se é preciso configurar hosts permitidos (plan, seção 3).
  *Pronto quando:* um container efêmero na rede do compose registra um run com artefato via `http://mlflow:5000`; o run aparece em `http://localhost:5000`; o arquivo está em `./mlruns/` com o dono do host.

- [x] **T08 — Script de fumaça.** Escrever `scripts/smoke/010_fase_a.sh` cobrindo CA-A1 a CA-A11 num projeto compose isolado (plan, seção 7).
  *Pronto quando:* o script passa do zero (`down -v` antes) e, rodado de novo logo depois, também passa. Os dados do projeto compose de desenvolvimento ficam intactos.

- [x] **T09 — README.** Seção "Como rodar": requisitos (Docker, RAM), `docker compose up -d`, URLs, como rodar o script de fumaça, notas para Linux (UID) e Windows (WSL2, `.wslconfig`), aviso de que as senhas padrão são só para uso local.
  *Pronto quando:* alguém seguindo só o README sobe a Fase A sem consultar outros arquivos.

- [x] **T10 — Medir e registrar.** Rodar `docker stats --no-stream` com a Fase A em repouso. Anotar o resultado no plan 000, seção 3, e acrescentar `infra/` e `scripts/` à estrutura do plan 000, seção 6.
  *Pronto quando:* a soma em repouso está registrada e é < 1 GB (CA-A10).

## Fase B — cada serviço entra com a sua spec

Cada spec de 005 a 009 inclui, no seu `tasks.md`, uma tarefa "entrar no compose" que segue as regras R1–R10 da spec 010, usa o `mem_limit` do plan 010, seção 5, e acrescenta seus critérios ao script de fumaça.

- [x] **T11 — `ingestor` no compose** (spec 006)
- [x] **T12 — `api` no compose** (spec 008)
- [ ] **T13 — `airflow` no compose** (spec 007), com DAGs despausadas na criação e `bootstrap_dataset` em `@once` (ADR 0007)
- [ ] **T14 — `edge-sim` no compose** (spec 005)
- [x] **T15 — `dashboard` no compose** (spec 009)
- [ ] **T16 — Fechamento.** Num clone limpo com os datasets em `data/raw/`, verificar CA-B1 a CA-B3, registrar o pico de RAM e o tempo do primeiro `up` completo no plan 000 e no README.
  *Pronto quando:* CA-B1 a CA-B3 passam e a spec 010 vai para o status **concluída**.
