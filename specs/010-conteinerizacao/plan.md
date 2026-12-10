# 010 — Conteinerização: plano

Status: **aprovada** · Spec: [`spec.md`](spec.md) · ADRs: 0003, 0007, 0010

## 1. Arquivos

| Arquivo | Novo/alterado | Conteúdo |
|---|---|---|
| `docker-compose.yml` | novo | Serviços da Fase A, rede, volumes e limites de memória |
| `.env.example` | novo | Todas as variáveis com os valores padrão e um comentário em cada |
| `.gitattributes` | novo | `* text=auto eol=lf`; `*.sh`, `*.conf`, `*.sql` e `Dockerfile` forçados em LF |
| `infra/mosquitto/mosquitto.conf` | novo | Listener, persistência, logs |
| `infra/mlflow/Dockerfile` | novo | Python slim + `mlflow` + `psycopg2-binary`, versões fixadas |
| `infra/mlflow/requirements.txt` | novo | Pins com `==` |
| `scripts/db/migrate.sh` | novo | Executor de migrações (seção 4) |
| `scripts/smoke/010_fase_a.sh` | novo | Verifica CA-A1 a CA-A11 num projeto compose isolado |
| `contracts/db/01_schema.sql` | alterado | Sai o `BEGIN;`/`COMMIT;`, porque o executor abre a transação (seção 4) |
| `contracts/db/README.md` | novo | Regras para escrever migrações |
| `README.md` | alterado | Seção "Como rodar", requisitos, avisos para Windows/WSL2 e Linux |
| `specs/000-arquitetura/plan.md` | alterado | Pastas `infra/` e `scripts/` na estrutura; RAM medida da Fase A |

## 2. Topologia da Fase A

```
                       rede "limiar" (bridge)
 ┌───────────────────────────────────────────────────────────────┐
 │  postgres ──healthy──> db-migrate ──completed──> mlflow (banco "mlflow")
 │     │                       └──────completed──> (ingestor, api, airflow… na Fase B)
 │     └──────────healthy─────────────────────────> mlflow
 │                                                               │
 │  mosquitto (independente)                                     │
 └───────────────────────────────────────────────────────────────┘
 host: 127.0.0.1:5432 (postgres) · 127.0.0.1:1883 (mosquitto) · 127.0.0.1:5000 (mlflow)
```

As portas no host são configuráveis (`LIMIAR_PG_PORT`, `LIMIAR_MQTT_PORT`, `LIMIAR_MLFLOW_PORT`) para não brigar com serviços que já existam na máquina.

**Por que o `mlflow` depende do `db-migrate`** (mudança na T07): o MLflow não usa o banco `limiar`, mas o `docker compose up --wait` (Compose v5.7) trata um serviço de execução única que terminou com código 0 como falha, a menos que outro serviço dependa dele com `service_completed_successfully`. Sem nenhum dependente na Fase A, o CA-A1 não passaria. O efeito colateral é aceitável: com uma migração quebrada, o MLflow também não sobe, e o `up` já falharia de qualquer jeito. Na Fase B, os serviços que usam o banco `limiar` também passam a depender do `db-migrate`.

## 3. Serviços

### `postgres`

- Imagem `postgres:16.16-alpine` (fixada na T01, seção 6).
- `POSTGRES_DB=limiar`, `POSTGRES_USER=${LIMIAR_PG_USER:-limiar}` e `POSTGRES_PASSWORD=${LIMIAR_PG_PASSWORD:-limiar-dev}`. Um superusuário único para os três bancos basta num ambiente local (ADR 0003).
- Só `contracts/db/00_databases.sql` vai para `/docker-entrypoint-initdb.d/`, montado como arquivo, read-only. O schema da aplicação **não** é aplicado pelo initdb, e sim pelo `db-migrate`.
- Volume nomeado `pgdata`.
- Healthcheck: `pg_isready -h 127.0.0.1 -U $USER -d limiar`. O `-h 127.0.0.1` importa: durante o initdb o servidor temporário só escuta no socket Unix, então o check por TCP só passa quando o servidor definitivo está no ar e os bancos já foram criados.

### `db-migrate`

- Mesma imagem do `postgres` (já tem `psql` e `sha256sum`), com `restart: "no"`.
- Monta `${LIMIAR_MIGRATIONS_DIR:-./contracts/db}:/migrations:ro` e `./scripts/db/migrate.sh:/migrate.sh:ro`.
- `depends_on: postgres (service_healthy)`.
- Os serviços da Fase B que usam o banco `limiar` declaram `depends_on: db-migrate (service_completed_successfully)`.

### `mosquitto`

- Imagem `eclipse-mosquitto:2.1.4-alpine` (fixada na T01, seção 6).
- `mosquitto.conf`:
  ```
  listener 1883
  allow_anonymous true          # só exposto em 127.0.0.1 (spec R5, R13)
  persistence true
  persistence_location /mosquitto/data/
  autosave_interval 30
  log_dest stdout
  log_type error
  log_type warning
  log_type notice
  ```
  O Mosquitto 2.x, sem um `listener` explícito, só aceita conexões do próprio container. Por isso a linha `listener 1883` é obrigatória.
- Volume nomeado `mosquitto-data`. A configuração entra por bind mount read-only.
- Healthcheck: `mosquitto_sub -h localhost -t '$$SYS/broker/uptime' -C 1 -W 3` (`$$` escapa o `$` no compose).

### `mlflow`

- Imagem própria (`infra/mlflow/Dockerfile`): `python:3.11.18-slim` + `mlflow==3.18.0` + `psycopg2-binary==2.9.13`. `HOME=/tmp`, para rodar com qualquer UID.
- `user: "${LIMIAR_UID:-1000}:${LIMIAR_GID:-1000}"` (spec R10).
- Comando:
  ```
  mlflow server --host 0.0.0.0 --port 5000
    --backend-store-uri postgresql+psycopg2://$USER:$PASS@postgres:5432/mlflow
    --serve-artifacts --artifacts-destination /mlruns
  ```
  Com `--serve-artifacts`, os runs novos recebem `mlflow-artifacts:/…` como local de artefato. O cliente envia os arquivos por HTTP ao servidor, e só o `mlflow` monta `./mlruns:/mlruns`.
- **Validação de Host (verificada na T07):** o `mlflow server --help` da 3.18.0 tem `--allowed-hosts`. Por padrão, ele só aceita `localhost` (qualquer porta) e IPs privados, e devolve 403 para outros nomes. O compose passa `--allowed-hosts=mlflow,mlflow:*,localhost,localhost:*,127.0.0.1,127.0.0.1:*`. O script de fumaça registra um run de outro container com `Host: mlflow:5000` (CA-A7). Um teste manual com um nome fora da lista recebeu 403.
- **Executor de jobs desligado (`MLFLOW_SERVER_ENABLE_JOB_EXECUTION=false`):** a 3.18.0 sobe, por padrão, um executor de jobs (huey) com ~8 processos Python, cerca de 1,9 GB, que estourava o `mem_limit` de 512m (o container era morto por OOM logo depois de ficar `healthy`). Esses jobs só servem a recursos de GenAI (juízes, rollups de traces), que o projeto não usa. Desligado, o MLflow fica em ~370 MB.
- **`--workers=1`:** o padrão é 4 processos uvicorn. Um basta para uso local e cabe no limite de 512m.
- **Pasta de artefatos configurável:** o bind é `${LIMIAR_MLRUNS_DIR:-./mlruns}:/mlruns`, para o script de fumaça usar uma pasta temporária e não sujar o `mlruns/` de desenvolvimento.
- Healthcheck: `python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:5000/health',timeout=3).status==200 else 1)"`.
- `depends_on: postgres (service_healthy)` e `db-migrate (service_completed_successfully)` (ver seção 2). O MLflow roda as próprias migrações (Alembic) no banco `mlflow` ao subir.

## 4. Executor de migrações (`scripts/db/migrate.sh`)

Decisão no ADR 0010. Comportamento:

1. Espera o banco, que já está saudável por causa do `depends_on`, e faz `SELECT pg_advisory_lock(…)` para garantir que só uma execução por vez mexe no banco.
2. Cria `public.schema_migration (filename TEXT PRIMARY KEY, sha256 CHAR(64) NOT NULL, applied_at TIMESTAMPTZ NOT NULL DEFAULT now())` se não existir.
3. Lista `/migrations/[0-9][0-9]_*.sql`, ignora `00_databases.sql`, ordena e falha se houver dois arquivos com o mesmo número.
4. Para cada arquivo:
   - **já registrado com o mesmo SHA-256:** pula;
   - **já registrado com outro SHA-256:** sai com código 1, com a mensagem `migração <arquivo> foi alterada depois de aplicada; crie uma nova migração`;
   - **novo:** roda numa única transação: `BEGIN; <conteúdo do arquivo>; INSERT INTO public.schema_migration …; COMMIT;`, com `psql -v ON_ERROR_STOP=1`. Se falhar, nada daquele arquivo fica aplicado e o script sai com código ≠ 0.
5. Imprime um resumo (`aplicadas: N, já aplicadas: M`).

**Regra para quem escreve migração** (vai para `contracts/db/README.md`): o arquivo não contém `BEGIN`/`COMMIT` nem comandos que não rodam dentro de transação (`CREATE DATABASE`, `CREATE INDEX CONCURRENTLY`, `VACUUM`). Uma mudança que quebra compatibilidade ganha um número novo, e um arquivo aplicado nunca é editado (Art. 3.3).

## 5. Orçamento de memória (`mem_limit`)

| Serviço | Fase | `mem_limit` | Estimativa em uso (plan 000) | Pico medido (T16) |
|---|---|---|---|---|
| postgres | A | 512m | 300 MB | 284 MiB |
| db-migrate | A | 64m | — (encerra) | — |
| mosquitto | A | 64m | 20 MB | 9 MiB |
| mlflow | A | 512m | 300 MB | 435 MiB |
| edge-sim | B | 1536m (era 2g) | 1,0–1,5 GB | 821 MiB |
| ingestor | B | 256m | 100 MB | 34 MiB |
| airflow-apiserver | B | 512m | — | 308 MiB |
| airflow-scheduler (onde rodam as tarefas) | B | 2560m (era 2g) | — | 2.026 MiB |
| airflow-dag-processor | B | 384m | — | 369 MiB |
| airflow-init | B | 512m | — (encerra) | — |
| api | B | 768m | 300–500 MB | 347 MiB |
| dashboard | B | 512m | 300 MB | 206 MiB |
| **Soma** | | **8.192 MiB** (7.616 MiB sem os dois que encerram) | ≤ 8 GB (Art. 1.4) | **pico somado: 4.355 MiB** |

*Medição da T16 (2026-12-10):* clone limpo, `docker stats` a cada 15 s durante as 6h50 até o primeiro champion com predições (`scripts/smoke/010_clone_limpo.sh`). O pico de cada serviço aconteceu em momentos diferentes, por isso a coluna não soma o pico total. Durante a extração com o edge-sim rodando (CA-B2), o pico somado foi de 3.973 MiB. O scheduler chegou a 99% do limite antigo no treino; o limite subiu para 2560m, e o do edge-sim, com folga grande, desceu para 1536m. A soma continua em 8 GiB.

Se um limite se mostrar apertado na medição, ele é ajustado aqui, sem passar a soma de 8 GB. Passar disso exige ADR.

## 6. Versões fixadas

Preenchido na T01, com a versão estável mais recente no dia da implementação (plan 000, "Política de versões").

| Componente | Restrição | Versão fixada | Data da consulta |
|---|---|---|---|
| `postgres` (imagem) | 16.x, alpine | `postgres:16.16-alpine` | 2026-12-02 |
| `eclipse-mosquitto` (imagem) | 2.x | `eclipse-mosquitto:2.1.4-alpine` | 2026-12-02 |
| `python` (base das imagens próprias) | 3.11.x, slim | `python:3.11.18-slim` | 2026-12-02 |
| `mlflow` (pip) | 3.x | `mlflow==3.18.0` | 2026-12-02 |
| `psycopg2-binary` (pip) | compatível com Python 3.11 | `psycopg2-binary==2.9.13` | 2026-12-02 |

Fontes: tags do Docker Hub e versões do PyPI consultadas no dia. Observações:

- No Postgres (≥ 10), a versão é `MAIOR.MENOR`, e o `MENOR` já é a versão de correção. `16.16` é o patch mais recente da série 16. Por isso o CA-A9 aceita `16.16` para o Postgres e exige `X.Y.Z` nas outras imagens.
- A série 2.1 do Mosquitto só publica tags `-alpine`. A 2.0.23 também estava disponível, mas a 2.1.4 é a estável mais recente da 2.x.
- A imagem própria do MLflow é marcada `limiar/mlflow:3.18.0` no compose. Ao mudar o `Dockerfile` ou o `requirements.txt`, troque a tag (ou rode `docker compose build mlflow`).

## 7. Script de fumaça (`scripts/smoke/010_fase_a.sh`)

- Roda num **projeto compose isolado** (`-p limiar-smoke`), com outras portas no host (`LIMIAR_*_PORT`) e uma cópia temporária de `contracts/db` (`LIMIAR_MIGRATIONS_DIR`). Assim, o `down -v` do teste **nunca apaga os dados de desenvolvimento**.
- Não precisa de nada instalado no host além de Docker e bash. Os clientes rodam dentro dos containers (`psql`, `mosquitto_pub/sub`, e o `python` da imagem do MLflow).
- Sai com código ≠ 0 no primeiro critério que falhar e imprime qual foi.
- Sempre faz `down -v` do projeto `limiar-smoke` e apaga os temporários ao sair (`trap`).
- **CA-A11 sem mexer no `.env` do usuário:** em vez de renomear o `.env` (arriscado se o script for interrompido), todo comando usa `--env-file` apontando para um arquivo vazio, e as variáveis `LIMIAR_*` do shell são descartadas no início. O efeito é o mesmo: o `up` roda só com os padrões do `docker-compose.yml` mais as portas e pastas do teste.
- **CA-A5 com o `mlflow` como dependente:** o script para o `mlflow`, edita a cópia de `01_schema.sql` e roda `up`. O `db-migrate` tem de sair com código ≠ 0 citando o arquivo, e o `mlflow` tem de continuar parado.
- Também usa `LIMIAR_MLRUNS_DIR` temporário e `LIMIAR_UID`/`LIMIAR_GID` = `id -u`/`id -g`, para o CA-A7 conferir o dono do artefato contra o usuário real.
- Portas padrão do teste: 15432, 11883 e 15000. Dá para mudar com `SMOKE_PG_PORT`, `SMOKE_MQTT_PORT` e `SMOKE_MLFLOW_PORT`.

## 8. Linux e Windows

- **Linux:** se o UID do usuário não for 1000, rodar com `LIMIAR_UID=$(id -u) LIMIAR_GID=$(id -g)` ou pôr esses valores no `.env`. O README explica.
- **Windows (WSL2):** clonar o repositório **dentro** do sistema de arquivos do WSL (`~/…`), não em `/mnt/c`, por desempenho dos bind mounts. Limitar a VM em `.wslconfig` (plan 000, seção 3). O `.gitattributes` garante LF nos scripts.
