# Limiar

Estimativa facial de idade e detecção de menoridade com pipeline completo de MLOps, rodando localmente em CPU.

Projeto individual da disciplina de Aprendizado de Máquina (CESAR School, unidade 2). Releitura de *"Underage Detection through a Multi-Task and MultiAge Approach for Screening Minors in Unconstrained Imagery"* (Gaul et al., 2025).

> Experimento acadêmico, não um produto de verificação de idade. Ver `specs/constitution.md`, Art. 2.5.

## Status

Cada componente segue spec → plan → tasks → código (constituição, Art. 9).

- **Spec 001 (dataset e EDA):** bootstrap do UTKFace e do FG-NET (recorte YuNet, splits, manifesto, banco) e EDA com 6 figuras, testados com datasets em miniatura. Falta rodar com os arquivos reais em `data/raw/`.
- **Spec 002 (embeddings):** extração FaRL/CLIP com cache por hash dos pesos. Pesos reais baixados e conferidos; ~6–7 imagens/s em CPU (perfil de energia `balanced`), ~1 h por backbone. Falta rodar sobre os dados reais.
- **Spec 003 (modelagem clássica):** baseline, 6 famílias do scikit-learn, k-fold, LOPO no FG-NET, Optuna e Grid Search, com tabela comparativa a partir do MLflow. Testada com dados sintéticos; falta rodar com os embeddings reais.
- **Spec 009 (dashboard):** Streamlit no compose, com as páginas Ao vivo (estado, indicadores, falso adulto por cabeça contra a meta de 1%, predições por minuto e totens, atualizando a cada 10 s), Resultados (EDA e tabelas das specs 003 e 004) e Sobre (limites éticos). Lê só a API e `reports/`.
- **Spec 007 (Airflow):** as quatro DAGs no Airflow 3.4 (bootstrap → extração → treino → champion, e inferência em lote a cada minuto), com etapas que pulam o que já foi feito e promoção do champion pela validação.
- **Spec 008 (API):** FastAPI no compose, servindo o alias `champion` do MLflow (troca de versão sem reiniciar), com inferência avulsa e em lote (`invalid_items`), consultas de predições, métricas ao vivo e totens. Toda resposta dos testes é validada contra o `openapi.yaml`. Fica `degraded` até a spec 007 promover um champion.
- **Spec 005 (edge simulado):** N totens num processo, com um encoder FaRL/CLIP compartilhado, publicando embeddings e status (Last Will, offline no desligamento normal) pelo MQTT, com autoverificação contra o contrato. Testado de ponta a ponta com o ingestor; falta o teste no compose com o FaRL real.
- **Spec 006 (ingestão):** ingestor MQTT → Postgres no compose, validando o contrato (inclusive `NaN`, datas e UUIDs), com sessão persistente, ack só depois do commit e rejeições registradas. Testado de ponta a ponta com Mosquitto e Postgres descartáveis.
- **Spec 004 (reprodução do paper):** núcleo implementado e testado com embeddings sintéticos (tarefas T01–T10). Falta rodar com os embeddings reais, que dependem das specs 001 e 002.
- **Spec 010 (compose):** Fase A pronta (Postgres, migrações, Mosquitto e MLflow), verificada pelo `scripts/smoke/010_fase_a.sh`. A Fase B entra junto com as specs 005–009.

## Desenvolvimento local (sem Docker)

Requer [uv](https://docs.astral.sh/uv/) e Python 3.11.

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch==2.15.0
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/pytest -m "not slow"      # testes unitários (~10 s)
.venv/bin/pytest                    # inclui integração com treino e MLflow (~1,5 min)
```

Rodar um experimento da spec 004 com dados sintéticos, gravando num MLflow local em SQLite:

```bash
.venv/bin/python -m limiar.experiments.run --experiment 04-multitarefa --runs m0,F --seeds 42 \
    --synthetic --tracking-uri sqlite:///$PWD/mlflow-dev.db
```

Com o compose de pé (spec 010), basta omitir `--tracking-uri`: o padrão é `http://localhost:5000`.

Preparar os dados (specs 001 e 002), com o Postgres do compose no ar e os arquivos em `data/raw/` (ver `data/README.md`):

```bash
.venv/bin/python -m limiar.bootstrap.run                       # recortes, splits, manifesto e ml.bootstrap_sample
.venv/bin/python -m limiar.eda                                 # figuras em reports/figuras/eda/
.venv/bin/python -m limiar.embeddings.extract --backbone farl-vit-b16 --benchmark 500
.venv/bin/python -m limiar.embeddings.extract --backbone farl-vit-b16 --threads 8
```

Modelos clássicos (spec 003), com os embeddings FaRL no banco:

```bash
.venv/bin/python -m limiar.classic.run --experiment todos          # 01, 02, 03 e a tabela em reports/tabelas/
```

Os testes marcados com `db` sobem um Postgres descartável via Docker (`.venv/bin/pytest -m db`).

## Onde está cada coisa

| Pasta | Conteúdo |
|---|---|
| `specs/` | `constitution.md` (regras que valem para tudo) e uma pasta `NNN-nome/` por componente |
| `contracts/` | Fonte da verdade entre componentes: `mqtt/`, `db/`, `api/`. Mudanças em `contracts/CHANGELOG.md` |
| `docs/adr/` | Decisões arquiteturais |
| `data/` | Só o `README.md` (origem e licença dos datasets). Os dados ficam fora do git |
| `notebooks/` | EDA e análise dos experimentos (só leem dados já preparados) |
| `src/limiar/` | Código compartilhado: features, modelos, avaliação |
| `embedded/` | `edge-sim`, o simulador de totens |
| `ingestor/` | Ingestor MQTT → Postgres |
| `dags/` | DAGs do Airflow |
| `api/` | API de inferência (FastAPI) |
| `app/` | Dashboard (Streamlit) |
| `mlruns/` | Artefatos do MLflow (volume, fora do git) |
| `reports/` | Relatório no template SBC |

## Como rodar

Tudo sobe com um comando (constituição, Art. 1; spec [`010-conteinerizacao`](specs/010-conteinerizacao/spec.md)). Hoje está pronta a **Fase A**, o esqueleto: Postgres, migrações do banco, broker MQTT e MLflow. Os outros serviços entram no compose junto com as suas specs.

### Requisitos

- Docker Engine com o plugin Compose v2 (testado com Docker 29.9 e Compose v5.7) e `bash`. Nada mais precisa estar instalado no host.
- CPU basta, nenhuma GPU é usada. A solução completa cabe em 8 GB de RAM. A Fase A sozinha usa uns 420 MB em repouso.
- Portas livres em `127.0.0.1`: 5432 (Postgres), 1883 (MQTT) e 5000 (MLflow). Todas podem ser trocadas (veja abaixo).

### Subir

```bash
docker compose up -d
```

Não há nenhum passo antes nem depois: não é preciso copiar `.env` nem criar banco. Na primeira vez, o compose constrói a imagem do MLflow, o que leva uns minutos. Para esperar tudo ficar saudável, use `docker compose up -d --wait`. Para ver o estado, use `docker compose ps`: o `db-migrate` aparece como `exited (0)`, porque roda uma vez e termina.

| Serviço | Endereço no host | Dentro da rede do compose |
|---|---|---|
| MLflow (UI e tracking) | <http://localhost:5000> | `http://mlflow:5000` |
| Postgres (bancos `limiar`, `airflow`, `mlflow`) | `localhost:5432`, usuário `limiar`, senha `limiar-dev` | `postgres:5432` |
| Broker MQTT | `localhost:1883` | `mosquitto:1883` |

Para registrar runs de um notebook ou script no host, use `MLFLOW_TRACKING_URI=http://localhost:5000`. Os artefatos são enviados ao servidor e ficam em `mlruns/`.

Para parar, use `docker compose down`, que mantém os dados. `docker compose down -v` **apaga** o banco e o broker.

### Mudar portas, senha ou usuário

Todas as variáveis têm padrão no `docker-compose.yml`. Para mudar alguma, copie [`.env.example`](.env.example) para `.env` e altere só o que precisar. Exemplo, se a porta 5432 já estiver em uso:

```bash
echo "LIMIAR_PG_PORT=5433" >> .env
```

> ⚠️ As senhas padrão (`limiar-dev`) servem **só para uso local**. As portas são publicadas apenas em `127.0.0.1`, e o broker MQTT aceita conexões anônimas por isso. Não exponha esses serviços em rede.

### Linux: dono dos arquivos

O MLflow grava em `mlruns/` com o UID/GID `1000` por padrão. Se `id -u` não for 1000 no seu usuário, rode assim (ou ponha os valores no `.env`):

```bash
LIMIAR_UID=$(id -u) LIMIAR_GID=$(id -g) docker compose up -d
```

### Windows (WSL2)

- Use o Docker Desktop com o backend WSL2, ou o Docker instalado dentro da distro.
- Clone o repositório **dentro** do sistema de arquivos do WSL (`~/projetos/...`), não em `/mnt/c/...`. Os bind mounts em `/mnt/c` são muito lentos.
- Limite a memória da VM em `%UserProfile%\.wslconfig` para o Windows não travar:
  ```ini
  [wsl2]
  memory=10GB
  ```
- O `.gitattributes` força LF nos scripts e configurações, então o clone no Windows não quebra os containers por causa de CRLF.

### Mudar o banco

O schema vive em [`contracts/db/`](contracts/db/README.md). Para mudar, crie uma migração numerada nova (`02_….sql`). O próximo `docker compose up -d` a aplica sem apagar dados. Um arquivo já aplicado nunca é editado (veja as regras em `contracts/db/README.md`).

### Teste de fumaça

```bash
scripts/smoke/010_fase_a.sh
```

Verifica os critérios CA-A1 a CA-A11 da spec 010 em cerca de 1 minuto. Ele roda num projeto compose separado (`limiar-smoke`), em outras portas (15432, 11883 e 15000), com cópias temporárias de `contracts/db` e `mlruns/`, e ignora o `.env`. Por isso **não toca nos seus dados de desenvolvimento**. No fim, ele apaga tudo o que criou. Sai com código 0 se tudo passar, ou com código ≠ 0 e o nome do critério que falhou.
