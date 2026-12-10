# Limiar

Estimativa facial de idade e detecção de menoridade com pipeline completo de MLOps, rodando localmente em CPU.

Projeto individual da disciplina de Aprendizado de Máquina (CESAR School, unidade 2). Releitura de *"Underage Detection through a Multi-Task and MultiAge Approach for Screening Minors in Unconstrained Imagery"* (Gaul et al., 2025).

> Experimento acadêmico, não um produto de verificação de idade. Ver `specs/constitution.md`, Art. 2.5.

## Status

Cada componente segue spec → plan → tasks → código (constituição, Art. 9).

- **Spec 001 (dataset e EDA):** bootstrap rodado com os dados reais: 23.703 imagens do UTKFace (splits train/val/test/stream) e 998 do FG-NET (82 pessoas), com recorte YuNet. EDA com 6 figuras em `reports/figuras/eda/`.
- **Spec 002 (embeddings):** FaRL e CLIP extraídos para as 22.330 imagens fora do `stream` (~1 h por backbone em CPU), com cache por hash dos pesos.
- **Spec 003 (modelagem clássica):** experimentos 01–03 rodados com os embeddings FaRL. Finais: KNN na idade (MAE 4,85 no teste) e MLP em `menor18` (F2@recall 0,99 de 0,860). Tabela em `reports/tabelas/comparacao_003.md`.
- **Spec 004 (reprodução do paper):** experimentos 04–06, protocolo B (LOPO no FG-NET) e hipóteses H1–H5 rodados com os hiperparâmetros do código dos autores (ADR 0012) e até 300 épocas (ADR 0013). A rodada 2 é a oficial (`reports/tabelas/hipoteses_004.md`); a rodada 1, de 20 épocas, fica registrada ao lado.
- **Spec 005 (edge simulado):** N totens num processo, com um encoder FaRL/CLIP compartilhado, publicando embeddings e status (Last Will, offline no desligamento normal) pelo MQTT, com autoverificação contra o contrato. Rodando no compose com o FaRL real.
- **Spec 006 (ingestão):** ingestor MQTT → Postgres no compose, validando o contrato (inclusive `NaN`, datas e UUIDs), com sessão persistente, ack só depois do commit e rejeições registradas.
- **Spec 007 (Airflow):** as quatro DAGs no Airflow 3.4 (bootstrap → extração → treino → champion, e inferência em lote a cada minuto), com etapas que pulam o que já foi feito e promoção do champion pela validação (a versão com o maior F2@18 de validação entre todas as registradas).
- **Spec 008 (API):** FastAPI no compose, servindo o alias `champion` do MLflow (troca de versão sem reiniciar), com inferência avulsa e em lote (`invalid_items`), consultas de predições, métricas ao vivo e totens. Toda resposta dos testes é validada contra o `openapi.yaml`.
- **Spec 009 (dashboard):** Streamlit no compose, com as páginas Ao vivo (estado, indicadores, falso adulto por cabeça contra a meta de 1%, predições por minuto e totens, atualizando a cada 10 s), Resultados (EDA e tabelas das specs 003 e 004) e Sobre (limites éticos). Lê só a API e `reports/`.
- **Spec 010 (compose):** concluída. Num clone limpo, só com os datasets em `data/raw/`, `docker compose up -d` chegou sozinho ao champion e às predições no dashboard em 6h50, com pico de 4,3 GB de RAM somados.
- **Spec 011 (relatório):** ainda não começou.

O registro do que foi feito, com as provas, está no diário de bordo, [`docs/diario.md`](docs/diario.md).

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
| `api/` | Imagem da API de inferência (FastAPI); o código fica em `src/limiar/api/` |
| `dashboard/` | Imagem do dashboard (Streamlit); o código fica em `src/limiar/dashboard/` |
| `mlruns/` | Artefatos do MLflow (volume, fora do git) |
| `reports/` | Relatório no template SBC |

## Como rodar

Tudo sobe com um comando (constituição, Art. 1; spec [`010-conteinerizacao`](specs/010-conteinerizacao/spec.md)). Sobem Postgres, migrações do banco, broker MQTT, MLflow, ingestor, edge-sim, API, dashboard e Airflow. Na primeira vez, as DAGs fazem sozinhas o bootstrap, a extração, o treino e a promoção do champion, desde que os datasets estejam em `data/raw/` (ver `data/README.md`).

### Requisitos

- Docker Engine com o plugin Compose v2 (testado com Docker 29.9 e Compose v5.7) e `bash`. Nada mais precisa estar instalado no host.
- CPU basta, nenhuma GPU é usada. Os limites de memória dos containers somam 8 GB. Medido num clone limpo, o pico somado foi de 4,3 GB; durante a extração, com o edge-sim rodando, ficou em 4,0 GB.
- Uns 15 GB livres em disco para as imagens (a do Airflow tem 6 GB) e mais 1,3 GB para os pesos dos backbones, baixados sozinhos em `data/models/`.
- Os datasets em `data/raw/`: `UTKFace.tar.gz` e `FGNET.zip` (origem e hashes em [`data/README.md`](data/README.md)).
- Portas livres em `127.0.0.1`: 5432 (Postgres), 1883 (MQTT), 5000 (MLflow), 8000 (API), 8501 (dashboard) e 8080 (Airflow). Todas podem ser trocadas (veja abaixo).

### Subir

```bash
docker compose up -d
```

Não há nenhum passo antes nem depois: não é preciso copiar `.env` nem criar banco. Na primeira vez, o compose constrói as imagens, o que leva alguns minutos. Para esperar tudo ficar saudável, use `docker compose up -d --wait`. Para ver o estado, use `docker compose ps`: o `db-migrate` aparece como `exited (0)`, porque roda uma vez e termina.

| Serviço | Endereço no host | Dentro da rede do compose |
|---|---|---|
| MLflow (UI e tracking) | <http://localhost:5000> | `http://mlflow:5000` |
| Postgres (bancos `limiar`, `airflow`, `mlflow`) | `localhost:5432`, usuário `limiar`, senha `limiar-dev` | `postgres:5432` |
| Broker MQTT | `localhost:1883` | `mosquitto:1883` |
| API (docs em `/docs`) | <http://localhost:8000> | `http://api:8000` |
| Dashboard | <http://localhost:8501> | `http://dashboard:8501` |
| Airflow (UI) | <http://localhost:8080> | `http://airflow-apiserver:8080` |

Para registrar runs de um notebook ou script no host, use `MLFLOW_TRACKING_URI=http://localhost:5000`. Os artefatos são enviados ao servidor e ficam em `mlruns/`.

Para parar, use `docker compose down`, que mantém os dados. `docker compose down -v` **apaga** o banco e o broker.

### O primeiro `up`: quanto demora

Na primeira vez, o Airflow processa tudo do zero, em CPU, sem nenhum comando seu. Num notebook com 12 núcleos, foram **6h50** até o champion e as primeiras predições:

| Etapa (DAG) | Tempo |
|---|---|
| `bootstrap_dataset`: recortes, splits e banco | 1 min |
| `extract_embeddings`: FaRL e depois CLIP | 2h14 + 1h48 |
| `train_models`: clássicos (01–03), paper (04–06), LOPO, registro e promoção | 1h18 + 1h15 + 14 min |

Enquanto isso, a API responde 503 (sem champion), e o dashboard mostra "Champion: ⚠️ nenhum ainda". Para acompanhar, abra o Airflow em <http://localhost:8080>; o avanço da extração aparece no log da tarefa (`7680/22330 (2,1 imagens/s)`). Os próximos `up` levam 1 a 2 minutos: as DAGs pulam o que já foi feito.

Não desligue nem suspenda o computador no meio. A extração retoma de onde parou, mas uma etapa de treino interrompida falha e precisa ser disparada de novo no Airflow (DAG `train_models`, botão de disparo).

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

Com todos os serviços (spec 010, Fase B):

```bash
scripts/smoke/010_fase_b.sh
```

Lê o compose resolvido, sem subir nada, e confere em poucos segundos: portas só em `127.0.0.1`, imagens com tag de patch, funcionamento sem `.env`, `mem_limit` em todo serviço (soma ≤ 8 GB), healthcheck em todo serviço de longa duração e `data/` montado só no edge-sim (para leitura) e no Airflow.

O teste de ponta a ponta num clone limpo leva horas e precisa dos datasets em `data/raw/`:

```bash
scripts/smoke/010_clone_limpo.sh
```

Ele clona o repositório numa pasta nova, sobe tudo num projeto compose separado (portas 2xxxx), mede a memória a cada 15 s e termina quando o dashboard tem predições do champion. O resumo, com os tempos das DAGs e os picos de memória, fica em `<clone>/clone_limpo/resumo.md`. Antes, pare o compose de desenvolvimento (`docker compose stop`), para a medição de memória não misturar os dois.
