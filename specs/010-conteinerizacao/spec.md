# 010 — Conteinerização (compose com um comando)

Status: **concluída** (2026-12-10) · Depende de: `specs/constitution.md` (Art. 1, 3, 7), `specs/000-arquitetura/plan.md`, ADRs 0003, 0007, 0010

## 1. Por quê

A constituição exige que a solução inteira suba com `docker compose up`, sem nenhum passo manual depois, em CPU, num notebook de 16 GB, usando até 8 GB (Art. 1). Exige também versões fixadas (Art. 7.1) e que o banco siga o contrato e receba migrações numeradas (Art. 3).

Esta spec define **as regras do compose e o esqueleto** que as outras specs vão completar. Não é preciso esperar todos os componentes para começar: o esqueleto (Postgres, migrações, Mosquitto e MLflow) é o que os experimentos 001–004 já precisam, já que todo número exige um run no MLflow (Art. 6).

## 2. Escopo

Duas fases:

| Fase | Serviços | Quando termina |
|---|---|---|
| **A — Esqueleto** | `postgres`, `db-migrate`, `mosquitto`, `mlflow` | Nesta spec |
| **B — Serviços da aplicação** | `edge-sim` (005), `ingestor` (006), `airflow` (007), `api` (008), `dashboard` (009) | Cada um entra junto com a sua spec, seguindo as regras da seção 4. A spec 010 só é concluída quando o último deles entrar e o critério CA-B1 passar |

Fora do escopo: deploy em nuvem, TLS, autenticação entre serviços, orquestração (Kubernetes, Swarm), GPU.

## 3. Histórias

- **H1 — Avaliador.** Como professor, eu clono o repositório, coloco os datasets em `data/raw/` como diz o README e rodo um único comando. Tudo sobe sozinho, inclusive o pipeline de treino, e eu acompanho pelo dashboard.
- **H2 — Desenvolvedor, nos experimentos.** Como dev, eu subo só o esqueleto e rodo os notebooks e scripts de treino registrando runs no MLflow, sem esperar Airflow, API e dashboard existirem.
- **H3 — Desenvolvedor, mudando o banco.** Como dev, quando eu acrescento uma migração numerada em `contracts/db/`, o próximo `up` a aplica sem eu apagar o volume e sem perder os dados.
- **H4 — Usuário Windows.** Como avaliador no Windows com WSL2, eu rodo o mesmo comando e funciona igual. Scripts não quebram por causa de fim de linha CRLF.

## 4. Requisitos

### Gerais (valem para todo serviço, em qualquer fase)

- **R1 — Um comando.** `docker compose up -d` sobe tudo. Nenhum passo manual depois: nada de copiar `.env`, rodar script de setup ou criar banco à mão. Toda variável tem valor padrão no próprio `docker-compose.yml` (`${VAR:-padrão}`). O `.env` é opcional e serve só para sobrescrever.
- **R2 — Versões fixadas.** Nenhuma imagem com `latest` ou só com a versão maior: toda imagem tem tag de patch (ex.: `16.x-alpine`). Toda dependência Python é fixada com `==` em `requirements*.txt`. As versões escolhidas ficam registradas no `plan.md` desta spec (Art. 7.1).
- **R3 — Saúde e ordem de subida.** Todo serviço de longa duração tem `healthcheck`. A ordem de subida usa `depends_on` com `condition: service_healthy` ou `service_completed_successfully`, nunca `sleep`.
- **R4 — Limite de memória.** Todo serviço declara `mem_limit`. A soma dos limites é **≤ 8 GB** (Art. 1.4). Um serviço que precise de mais exige um ADR.
- **R5 — Portas só no localhost.** Toda porta publicada no host é ligada a `127.0.0.1`, nunca a `0.0.0.0`. Os serviços se falam pela rede interna do compose, pelo nome do serviço.
- **R6 — Sem imagens no caminho em tempo real.** Só os serviços que leem datasets (`edge-sim` e `airflow`) montam `data/`. Nenhum outro serviço monta esse volume (Art. 2.2).
- **R7 — Sem segredos no git.** O repositório tem um `.env.example` documentado. As senhas padrão são de desenvolvimento local, e o README avisa isso.
- **R8 — CPU.** Nenhuma imagem depende de GPU. Imagens com PyTorch instalam a variante CPU (Art. 7.2).
- **R9 — Fim de linha.** Scripts e arquivos de configuração montados nos containers usam LF, garantido por `.gitattributes`.
- **R10 — Arquivos do host com o dono certo.** Os volumes montados do repositório (`mlruns/`, `data/`) são gravados com o UID/GID do usuário do host, configurável e com padrão 1000. Isso evita que arquivos de root apareçam no repositório.

### Fase A — esqueleto

- **R11 — Postgres.** PostgreSQL 16 com o banco `limiar` criado por `POSTGRES_DB` e os bancos `airflow` e `mlflow` criados por `contracts/db/00_databases.sql` no primeiro `up` (ADR 0003). Dados num volume nomeado.
- **R12 — Migrações.** O serviço `db-migrate` roda uma vez a cada `up` (ADR 0010):
  - aplica, em ordem numérica, os arquivos `contracts/db/NN_*.sql` com `NN ≥ 01` que ainda não foram aplicados;
  - registra cada um em `public.schema_migration` com nome do arquivo, SHA-256 e data;
  - rodar de novo sem arquivo novo não muda nada;
  - se um arquivo já aplicado tiver sido editado (SHA-256 diferente), falha com mensagem clara e não aplica mais nada;
  - os serviços que usam o banco `limiar` só sobem depois que ele termina com sucesso.
- **R13 — Mosquitto.** Eclipse Mosquitto 2.x:
  - listener 1883 acessível na rede do compose;
  - persistência ligada, para mensagens retained e sessões persistentes sobreviverem a um restart (contrato MQTT, "Armadilhas de implementação");
  - acesso anônimo permitido, porque o broker só é exposto em `127.0.0.1` (R5). Essa escolha fica registrada no plan.
- **R14 — MLflow.** MLflow 3.x com backend no banco `mlflow` do Postgres. Ele serve os artefatos pelo próprio servidor (`--serve-artifacts`), então os clientes (notebooks, Airflow, API) só precisam da URL de tracking, sem montar `mlruns/`. Os artefatos ficam no bind mount `./mlruns`. A UI fica em `http://localhost:5000`.

## 5. Critérios de aceite

Todos verificáveis pelo script de fumaça da Fase A (ver `tasks.md`). Partem de um estado limpo (`docker compose down -v`).

| ID | Critério | Como verificar |
|---|---|---|
| CA-A1 | `docker compose up -d --wait` termina com código 0 e todos os serviços da Fase A ficam `healthy` (ou `exited (0)`, no caso do `db-migrate`) | Saída do comando e `docker compose ps` |
| CA-A2 | Os bancos `limiar`, `airflow` e `mlflow` existem. `limiar` tem os schemas `raw` e `ml`, 10 tabelas e 2 views do contrato | `psql` no container: contagem em `information_schema` |
| CA-A3 | Rodar `docker compose up -d` de novo não aplica nada: `public.schema_migration` continua com as mesmas linhas | Contagem antes e depois |
| CA-A4 | Uma migração nova `02_teste.sql` é aplicada no próximo `up` sem apagar o volume, e os dados de antes continuam lá | Script de fumaça cria uma migração temporária, insere uma linha antes, confere depois e desfaz |
| CA-A5 | Editar um arquivo já aplicado faz o `db-migrate` sair com código ≠ 0, com uma mensagem que cita o arquivo, e os serviços dependentes não sobem | Script de fumaça altera uma cópia temporária |
| CA-A6 | Uma mensagem publicada como retained em `limiar/v1/devices/totem-01/status` (o exemplo `device_status.online.json`) continua sendo entregue depois de `docker compose restart mosquitto` | `mosquitto_pub` / `mosquitto_sub` no container |
| CA-A7 | Um run com um parâmetro, uma métrica e um artefato, registrado de dentro da rede do compose, aparece na UI. O arquivo do artefato fica em `./mlruns/` com o dono do host, e o run continua lá depois de `docker compose restart mlflow` | Cliente MLflow num container efêmero + `stat` no host |
| CA-A8 | Nenhuma porta publicada em `0.0.0.0` | `docker compose ps --format json` |
| CA-A9 | Nenhuma imagem com `latest` ou sem tag de patch | `grep` no `docker-compose.yml` e nos `Dockerfile`s |
| CA-A10 | Em repouso, a Fase A usa menos de 1 GB de RAM somados | `docker stats --no-stream` |
| CA-A11 | O `up` funciona sem nenhum arquivo `.env` | O script de fumaça roda com o `.env` renomeado |

### Fase B — fecha a spec

| ID | Critério |
|---|---|
| CA-B1 | Com todos os serviços no compose, num clone limpo com os datasets em `data/raw/`, `docker compose up -d` leva o sistema até ter um modelo `champion` e predições aparecendo no dashboard, sem intervenção (ADR 0007) |
| CA-B2 | O pico de RAM somado durante `extract_embeddings` com o `edge-sim` rodando fica ≤ 8 GB, medido e registrado no plan 000, seção 3 |
| CA-B3 | Os critérios CA-A8, CA-A9 e CA-A11 continuam valendo com todos os serviços |

## 6. Riscos e perguntas em aberto

- **MLflow 3.x e cabeçalho Host.** Versões recentes podem validar o cabeçalho `Host` e recusar `mlflow:5000` vindo de outro container. Se acontecer, configurar os hosts permitidos (ver plan).
- **Imagem oficial do MLflow sem driver do Postgres.** Provavelmente será preciso uma imagem própria com `psycopg2-binary`.
- **Tempo do primeiro `up` completo (Fase B).** Extração e treino podem levar horas em CPU. O CA-B1 não tem limite de tempo, mas o tempo medido vai para o README.
