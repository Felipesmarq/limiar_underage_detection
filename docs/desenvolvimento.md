# Desenvolvimento

Guia para quem vai mexer no código. Para só rodar o sistema, veja o [README](../README.md).

Cada componente segue spec → plano → tarefas → código ([constituição](../specs/constitution.md), Art. 9). O registro do que foi feito, com as provas, está no [diário de bordo](diario.md).

## Ambiente local (sem Docker)

Requer [uv](https://docs.astral.sh/uv/) e Python 3.11.

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch==2.15.0
uv pip install --python .venv/bin/python -e ".[dev]"
```

## Testes

```bash
.venv/bin/pytest -m "not slow"      # rápidos (~5 min; 225 testes em 2026-12-10)
.venv/bin/pytest                    # inclui os de integração com treino e MLflow
```

Os testes marcados com `db` sobem um Postgres descartável via Docker (`.venv/bin/pytest -m db`), e os de ponta a ponta com MQTT sobem um Mosquitto descartável.

## Rodar as etapas à mão

Com o compose no ar, os comandos abaixo usam o Postgres e o MLflow dele (o padrão do tracking é `http://localhost:5000`). Se a porta do Postgres foi trocada no `.env`, ajuste `LIMIAR_DATABASE_URL`.

Preparar os dados (specs 001 e 002), com os arquivos em `data/raw/`:

```bash
.venv/bin/python -m limiar.bootstrap.run                       # recortes, splits, manifesto e ml.bootstrap_sample
.venv/bin/python -m limiar.eda                                 # figuras em reports/figuras/eda/
.venv/bin/python -m limiar.embeddings.extract --backbone farl-vit-b16 --benchmark 500
.venv/bin/python -m limiar.embeddings.extract --backbone farl-vit-b16 --threads 8
```

Modelos clássicos (spec 003), com os embeddings FaRL no banco:

```bash
.venv/bin/python -m limiar.classic.run --experiment todos      # 01, 02, 03 e a tabela em reports/tabelas/
```

Um experimento da spec 004 com dados sintéticos, gravando num MLflow local em SQLite:

```bash
.venv/bin/python -m limiar.experiments.run --experiment 04-multitarefa --runs m0,F --seeds 42 \
    --synthetic --tracking-uri sqlite:///$PWD/mlflow-dev.db
```

Para registrar runs de um notebook ou script no host, use `MLFLOW_TRACKING_URI=http://localhost:5000`. Os artefatos são enviados ao servidor e ficam em `mlruns/`.

## Mudar o banco

O schema vive em [`contracts/db/`](../contracts/db/README.md). Para mudar, crie uma migração numerada nova (`02_….sql`). O próximo `docker compose up -d` a aplica sem apagar dados. Um arquivo já aplicado nunca é editado (regras em `contracts/db/README.md`).

## Testes de fumaça do compose (spec 010)

Fase A (Postgres, migrações, Mosquitto e MLflow), em cerca de 1 minuto:

```bash
scripts/smoke/010_fase_a.sh
```

Roda num projeto compose separado (`limiar-smoke`), em outras portas (15432, 11883 e 15000), com cópias temporárias de `contracts/db` e `mlruns/`, e ignora o `.env`. Não toca nos dados de desenvolvimento e apaga tudo o que criou no fim.

Todos os serviços, em poucos segundos e sem subir nada:

```bash
scripts/smoke/010_fase_b.sh
```

Confere no compose resolvido: portas só em `127.0.0.1`, imagens com tag de patch, funcionamento sem `.env`, `mem_limit` em todo serviço (soma ≤ 8 GB), healthcheck em todo serviço de longa duração e `data/` montado só no edge-sim (para leitura) e no Airflow.

De ponta a ponta, num clone limpo (leva horas e precisa dos datasets em `data/raw/`):

```bash
scripts/smoke/010_clone_limpo.sh
```

Clona o repositório numa pasta nova, sobe tudo num projeto compose separado (portas 2xxxx), mede a memória a cada 15 s e termina quando o dashboard tem predições do champion. O resumo fica em `<clone>/clone_limpo/resumo.md`. Antes, pare o compose de desenvolvimento (`docker compose stop`), para a medição de memória não misturar os dois.
