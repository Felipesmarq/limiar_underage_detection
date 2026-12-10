# Limiar

Estimativa facial de idade e detecção de menoridade, com um pipeline completo de MLOps que roda num computador comum, só com CPU.

Projeto individual da disciplina de Aprendizado de Máquina (CESAR School, unidade 2). É uma releitura do artigo *"Underage Detection through a Multi-Task and MultiAge Approach for Screening Minors in Unconstrained Imagery"* (Gaul et al., 2025).

> Experimento acadêmico, não um produto de verificação de idade. Os limites éticos estão na [constituição do projeto](specs/constitution.md), Art. 2.5, e na página "Sobre" do dashboard.

## O que é o sistema

O sistema estima a idade de uma pessoa a partir do rosto e decide se ela tem menos de 12, 13, 15, 16, 18 ou 21 anos. A regra de decisão aceita no máximo 1% de menores classificados como adultos (recall de 0,99).

Ele faz duas coisas:

1. **Reproduz o artigo em escala reduzida.** Cada rosto vira um vetor de 512 números, uma única vez, por um modelo de visão pré-treinado e congelado (FaRL ou CLIP ViT-B/16). Sobre esses vetores são treinados modelos clássicos (scikit-learn) e a rede multitarefa do artigo (PyTorch). Por isso tudo cabe numa CPU. Os dados são o UTKFace (treino e teste) e o FG-NET (teste externo).
2. **Coloca o modelo em operação, de ponta a ponta.** Totens simulados publicam os vetores dos rostos (nunca a imagem) por MQTT. O sistema grava os eventos, faz a inferência a cada minuto com o modelo campeão e mostra as métricas ao vivo num dashboard.

## Visão geral

```
                 ┌──────────────── caminho em tempo real ────────────────┐
 [edge-sim] ──MQTT──> [mosquitto] ──> [ingestor] ──> [postgres] <── [airflow: batch_inference] ──> [api]
 (embedding,                                             ▲                                          │
  sem imagem)                                            │                                          ▼
                                                         └──────────── [dashboard] <────────────────┘

                 ┌──────────────── caminho de treino ────────────────────┐
 [airflow: bootstrap_dataset] ──> [airflow: extract_embeddings] ──> [airflow: train_models] ──> [mlflow registry]
                                                                                                   │ alias "champion"
                                                                                                   ▼
                                                                                                 [api]
```

| Serviço | O que faz |
|---|---|
| `edge-sim` | Simula totens: lê rostos do UTKFace reservados para a demonstração, extrai o vetor e publica por MQTT. É o único que vê imagens |
| `mosquitto` | Broker MQTT |
| `ingestor` | Valida cada mensagem contra o contrato e grava no Postgres |
| `postgres` | Banco da aplicação e também do Airflow e do MLflow |
| `airflow` | Orquestra tudo: preparação dos dados, extração dos vetores, treino, promoção do campeão e inferência a cada minuto |
| `mlflow` | Registra cada experimento e guarda os modelos. O alias `champion` define o modelo servido |
| `api` | FastAPI: inferência e consulta de predições, métricas e totens |
| `dashboard` | Streamlit: métricas ao vivo, resultados dos experimentos e limites éticos |

O relatório do projeto, no formato de artigo da SBC, está em [`reports/relatorio/relatorio.pdf`](reports/relatorio/relatorio.pdf). Os resultados dos experimentos ficam em [`reports/tabelas/`](reports/tabelas/), e as figuras da análise exploratória em [`reports/figuras/eda/`](reports/figuras/eda/). O dashboard mostra os dois na página "Resultados".

### Onde está cada coisa

| Pasta | Conteúdo |
|---|---|
| `specs/` | Constituição do projeto e uma pasta por componente (spec, plano e tarefas) |
| `contracts/` | Contratos entre os componentes: MQTT, banco e API |
| `docs/` | Decisões de arquitetura (`adr/`), método do artigo (`paper/`), diário de bordo e guia de desenvolvimento |
| `src/limiar/` | Todo o código Python |
| `dags/` | DAGs do Airflow |
| `embedded/`, `ingestor/`, `api/`, `dashboard/`, `infra/` | Imagens Docker de cada serviço |
| `tests/` | Testes automatizados |
| `reports/` | Tabelas e figuras dos resultados |
| `data/` | Só o `README.md` com a origem dos datasets. Os dados ficam fora do git |

## Como rodar

### 1. Requisitos

- Docker com o plugin Compose v2 (testado com Docker 29.9 e Compose v5.7). Nada mais precisa estar instalado.
- CPU basta; nenhuma GPU é usada. Os limites de memória dos containers somam 8 GB. O pico medido foi de 4,3 GB.
- Cerca de 15 GB livres em disco para as imagens, mais 1,3 GB para os pesos dos modelos, que são baixados sozinhos.
- As portas abaixo livres em `127.0.0.1` (dá para trocar, veja o passo 5).

### 2. Colocar os datasets em `data/raw/`

As licenças não permitem redistribuir os datasets, então eles não estão no repositório. Baixe os dois arquivos e coloque-os em `data/raw/` com estes nomes:

```
data/raw/UTKFace.tar.gz
data/raw/FGNET.zip
```

De onde baixar e os SHA-256 esperados estão em [`data/README.md`](data/README.md).

### 3. Subir

```bash
docker compose up -d
```

Não há nenhum passo antes nem depois: não é preciso criar `.env` nem banco. Para ver o estado dos serviços:

```bash
docker compose ps
```

O `db-migrate` e o `airflow-init` aparecem como encerrados (`exited (0)`): eles rodam uma vez e terminam.

### 4. Acessar

| Serviço | Endereço (porta padrão) |
|---|---|
| Dashboard | <http://localhost:8501> |
| API (documentação interativa) | <http://localhost:8000/docs> |
| Airflow | <http://localhost:8080> |
| MLflow | <http://localhost:5000> |
| Postgres | `localhost:5432`, usuário `limiar`, senha `limiar-dev` |
| Broker MQTT | `localhost:1883` |

Se alguma porta foi trocada no `.env`, o endereço muda junto. A coluna `PORTS` do `docker compose ps` mostra as portas em uso.

### 5. Trocar uma porta, se já estiver ocupada

Todas as variáveis têm padrão no `docker-compose.yml`. Para trocar alguma, crie um `.env` na raiz (o modelo, com todas as variáveis comentadas, é o [`.env.example`](.env.example)). Por exemplo, se as portas 5432, 8000 e 8501 já estiverem em uso:

```bash
printf 'LIMIAR_PG_PORT=5433\nLIMIAR_API_PORT=8001\nLIMIAR_DASHBOARD_PORT=8502\n' >> .env
docker compose up -d
```

Aí o dashboard fica em <http://localhost:8502> e a API em <http://localhost:8001/docs>.

> ⚠️ As senhas padrão (`limiar-dev`) servem **só para uso local**. As portas são publicadas apenas em `127.0.0.1`. Não exponha esses serviços em rede.

### 6. A primeira vez demora

Na primeira vez, o Airflow faz tudo do zero, sozinho: prepara os dados, extrai os vetores com os dois modelos de visão, treina todos os experimentos e promove o modelo campeão. Num notebook com 12 núcleos, foram **6h50** até as primeiras predições no dashboard:

| Etapa | Tempo |
|---|---|
| Preparar os dados (`bootstrap_dataset`) | 1 min |
| Extrair os vetores FaRL e CLIP (`extract_embeddings`) | 2h14 + 1h48 |
| Treinar e promover o campeão (`train_models`) | 2h47 |

Enquanto isso, o dashboard mostra "Champion: ⚠️ nenhum ainda". Para acompanhar, abra o Airflow: o avanço da extração aparece no log da tarefa, como `7680/22330 (2,1 imagens/s)`.

Não desligue nem suspenda o computador no meio. A extração retoma de onde parou, mas uma etapa de treino interrompida falha e precisa ser disparada de novo no Airflow (DAG `train_models`).

Das próximas vezes, `docker compose up -d` leva 1 a 2 minutos: as DAGs reconhecem o que já foi feito e pulam.

### 7. Parar

```bash
docker compose down
```

Isso mantém os dados. `docker compose down -v` **apaga** o banco, os modelos registrados e o broker.

### Linux: dono dos arquivos

Os containers gravam em `data/` e `mlruns/` com o usuário 1000. Se `id -u` não der 1000, ponha o seu no `.env`:

```bash
printf 'LIMIAR_UID=%s\nLIMIAR_GID=%s\n' "$(id -u)" "$(id -g)" >> .env
```

### Windows (WSL2)

- Use o Docker Desktop com o backend WSL2, ou o Docker instalado dentro da distro.
- Clone o repositório **dentro** do WSL (`~/projetos/...`), não em `/mnt/c/...`, que é muito lento.
- Limite a memória da VM em `%UserProfile%\.wslconfig` para o Windows não travar:
  ```ini
  [wsl2]
  memory=10GB
  ```

## Para quem vai desenvolver

Ambiente local sem Docker, testes, testes de fumaça do compose e comandos de cada etapa: [`docs/desenvolvimento.md`](docs/desenvolvimento.md).
