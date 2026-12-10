# 000 — Arquitetura e stack

Status: **aprovada** (sistema implementado e verificado num clone limpo em 2026-12-10) · Depende de: `specs/constitution.md`

## 1. Visão geral

O sistema reproduz o paper em escala reduzida e o coloca num pipeline completo de MLOps, rodando localmente em CPU.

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

**Ideia central:** os backbones (FaRL e CLIP ViT-B/16) ficam congelados. Cada imagem vira um vetor de 512 números **uma única vez**. Todo o aprendizado acontece sobre esses vetores: modelos clássicos (scikit-learn) e o MLP multitarefa do paper (PyTorch). Por isso o projeto cabe numa CPU.

## 2. Componentes e stack

| Serviço (compose) | Responsabilidade | Tecnologia | Por quê |
|---|---|---|---|
| `postgres` | Banco da aplicação + metadados do Airflow e do MLflow (bancos separados na mesma instância) | PostgreSQL 16 | Uma instância só para economizar RAM. Suporta arrays (`REAL[]`) para embeddings |
| `mosquitto` | Broker MQTT | Eclipse Mosquitto 2.x | Leve (~10 MB de RAM), padrão de mercado |
| `edge-sim` | Simula N totens de verificação: lê imagens do split `stream`, usa o recorte do UTKFace como no treino (ou detecta e recorta com YuNet, no modo `yunet`; spec 005), extrai o embedding e publica | Python 3.11, PyTorch CPU, OpenCV (YuNet), paho-mqtt 2.x | O único componente que vê imagens. Cumpre o Artigo 2 |
| `ingestor` | Assina os tópicos, valida o payload contra o JSON Schema e grava em `raw.*` | Python 3.11, paho-mqtt, jsonschema, psycopg 3 | Separa transporte de persistência. Rejeita mensagem fora do contrato |
| `airflow` | Orquestra as DAGs (seção 4) | Apache Airflow 3.x, `LocalExecutor`, imagem própria com as dependências de ML | Exigência da disciplina. `LocalExecutor` dispensa Redis/Celery |
| `mlflow` | Tracking, artefatos e Model Registry | MLflow 3.x, backend no Postgres, artefatos no volume `mlruns/` | Exigência da disciplina. Alias `champion` define o modelo servido |
| `api` | Inferência e consulta de predições e métricas | FastAPI + Pydantic v2 + Uvicorn | Contrato OpenAPI gerado e validado automaticamente |
| `dashboard` | Monitoramento ao vivo e resultados dos experimentos | Streamlit | Rápido de construir, consome API e Postgres |

Bibliotecas de ML: scikit-learn, PyTorch (CPU), Optuna, pandas, matplotlib/seaborn, `open_clip` ou `clip` para carregar FaRL e CLIP (o FaRL usa a mesma arquitetura do CLIP ViT-B/16).

**Política de versões:** cada imagem e pacote é fixado na versão estável mais recente **no dia em que a spec 010 for implementada**, e as versões ficam registradas em `requirements*.txt` e no `docker-compose.yml`.

## 3. Orçamento de memória (estimativa a validar)

| Serviço | RAM estimada |
|---|---|
| postgres | 300 MB |
| mosquitto | 20 MB |
| edge-sim (ViT-B/16 carregado) | 1,0–1,5 GB |
| ingestor | 100 MB |
| airflow (scheduler + api-server + dag-processor) | 1,5–2,5 GB (pico na extração de embeddings) |
| mlflow | 300 MB |
| api (só o MLP/modelo clássico, sem backbone) | 300–500 MB |
| dashboard | 300 MB |
| **Total** | **~4–6 GB** (limite da constituição: 8 GB) |

No Windows, o Docker roda dentro do WSL2. Limite a VM em `%UserProfile%\.wslconfig` (`memory=10GB`) para o sistema não travar.

**Medido — Fase A em repouso** (spec 010, T10; `docker stats --no-stream`, 2026-12-02, notebook de desenvolvimento com 14 GB, Docker 29.9):

| Serviço | RAM em repouso | `mem_limit` |
|---|---|---|
| postgres | 41–51 MiB | 512m |
| mosquitto | 3 MiB | 64m |
| mlflow (1 worker, executor de jobs desligado) | 367–370 MiB | 512m |
| db-migrate | — (encerra) | 64m |
| **Soma** | **413–424 MiB** | < 1 GB (CA-A10) |

O MLflow 3.18 sobe, por padrão, um executor de jobs com ~8 processos (~1,9 GB). Ele foi desligado (`MLFLOW_SERVER_ENABLE_JOB_EXECUTION=false`, plan 010, seção 3). O pico com a Fase B será medido na T16 (CA-B2).

**Medido — sistema completo** (spec 010, T16; clone limpo, `docker stats` a cada 15 s, 2026-12-10, notebook com 12 núcleos e 14 GB): pico somado de **4.355 MiB** em todo o primeiro `up` e de **3.973 MiB** durante a extração de embeddings com o edge-sim rodando (CA-B2, limite de 8 GB). Por serviço, os picos foram: airflow-scheduler 2.026 MiB (no treino), edge-sim 821 MiB, mlflow 435 MiB, dag-processor 369 MiB, api 347 MiB, apiserver 308 MiB, postgres 284 MiB, dashboard 206 MiB, ingestor 34 MiB, mosquitto 9 MiB. A tabela completa e os limites ajustados estão no plan 010, seção 5.

Tempo do primeiro `up` completo, até o champion com predições: **6h50** nesta máquina (bootstrap 1 min, extração FaRL 2h14 e CLIP 1h48, modelos clássicos 1h18, paper 1h15, LOPO 14 min).

## 4. DAGs do Airflow

| DAG | Gatilho | O que faz |
|---|---|---|
| `bootstrap_dataset` | `@once`, automático no primeiro `up` (ADR 0007) | Lê UTKFace e FG-NET de `data/raw/` → confere SHA-256 (falha com mensagem clara se faltar arquivo) → recorta rostos do FG-NET (YuNet) → cria splits e folds → grava `ml.bootstrap_sample` |
| `extract_embeddings` | Asset produzido por `bootstrap_dataset`, uma vez por backbone | Extrai embeddings FaRL e CLIP → grava `ml.bootstrap_embedding` (com hash dos pesos) |
| `train_models` | Asset produzido por `extract_embeddings` (e manual para novas rodadas) | Roda os experimentos 01–06 → registra no MLflow → promove `champion` se melhorar o F2@18 na validação |
| `batch_inference` | a cada 1 min | Lê backbone e hash do champion em `GET /v1/model` → busca em `ml.v_pending_event` só eventos desse par → `POST /v1/predict/batch` (lotes de até 256) → grava `ml.prediction` e `ml.prediction_head`; itens apontados em `invalid_items` vão para `ml.prediction_failure` (ADR 0009) |

Splits do UTKFace (estratificados por faixa etária): **70% treino / 10% validação / 10% teste / 10% stream**. O split `stream` é reservado para a demonstração ao vivo e não é usado em nenhuma avaliação do relatório.

## 5. Modelagem (como a spec da disciplina é atendida)

| Exigência da disciplina | Como fica no projeto |
|---|---|
| Baseline | Regressão Linear (idade) e Regressão Logística (menor de 18) sobre embeddings FaRL |
| ≥ 3 modelos comparados | KNN, Árvore de Decisão, Random Forest, AdaBoost e MLP (scikit-learn), nas mesmas duas tarefas |
| Holdout | Split treino/validação/teste do UTKFace |
| k-fold | `StratifiedKFold` (k=5, estratificado por faixa etária) no treino do UTKFace |
| Leave-One-Out | *Leave-One-Person-Out* no FG-NET (82 pessoas) |
| Otimização | Optuna (TPE) para os melhores modelos + Grid Search no KNN para comparar estratégias |
| Reprodução do paper | MLP multitarefa em PyTorch na configuração final do paper (modelo F): tronco IND-256, cabeça de idade softmax de 102 classes, cabeças binárias 12, 15, 18 e 21 com BCE, amostragem balanceada por idade e age gap relativo. Comparado com o MLP "só idade" (modelo 0). Focal com α e tronco WS entram como ablação. Detalhes em `docs/paper/metodo.md` e ADR 0011 |
| Contribuição a) | Cabeças extras para 13 e 16 anos |
| Contribuição b) | Mesmo pipeline com embeddings CLIP ViT-B/16 no lugar do FaRL |

> Enquadramento decidido pelo autor em 2026-12-10: o MLP multitarefa em PyTorch conta como o MLP da lista de modelos comparados. O MLP do scikit-learn, também rodado na spec 003, fica como referência (spec 011, R8).

## 6. Estrutura do repositório

```
/
├── specs/                 # constitution.md + uma pasta por componente
├── contracts/             # mqtt/, db/, api/ — fonte da verdade
├── docs/                  # adr/ (decisões), paper/ (método do artigo), diario.md, desenvolvimento.md
├── data/                  # README.md com licenças; dados fora do git
├── notebooks/             # EDA (só leem dados prontos)
├── src/limiar/            # todo o código Python (dados, embeddings, modelos, API, dashboard, pipeline)
├── embedded/              # imagem do edge-sim
├── ingestor/              # imagem do ingestor
├── dags/                  # DAGs do Airflow
├── api/                   # imagem da API
├── dashboard/             # imagem do dashboard Streamlit
├── tests/                 # testes automatizados
├── mlruns/                # artefatos do MLflow (volume)
├── reports/               # tabelas e figuras dos resultados; relatório SBC (spec 011)
├── infra/                 # configuração e Dockerfiles de serviços de terceiros (mosquitto/, mlflow/, airflow/)
├── scripts/               # db/migrate.sh (executor de migrações), smoke/ (testes de fumaça do compose)
├── docker-compose.yml
├── .env.example           # variáveis opcionais do compose, com os padrões
└── README.md
```

## 7. Mapa de specs

| Spec | Componente | Depende de |
|---|---|---|
| 001-dataset-bootstrap-eda | Download, splits, EDA e ≥ 5 visualizações | — |
| 002-extracao-embeddings | FaRL + CLIP, cache com hash | 001 |
| 003-modelagem-classica | Baseline, comparação, validação, Optuna | 002 |
| 004-multitarefa-paper | Reprodução + contribuições a) e b) | 002 |
| 005-edge-mqtt | Simulador de totens | contratos |
| 006-ingestao | Ingestor MQTT → Postgres | contratos |
| 007-pipeline-airflow | As quatro DAGs | 001–006 |
| 008-api-inferencia | FastAPI | contratos, 004 |
| 009-dashboard | Streamlit | 008 |
| 010-conteinerizacao | Compose com um comando | todos |
| 011-relatorio-sbc | Relatório no template SBC | todos |

Ordem sugerida para um dev solo: **001 → 002 → 003 → 004** (o grosso da nota: 15% + 30%) em paralelo com o esqueleto **010** (compose com postgres, mosquitto e mlflow), depois **005 → 006 → 008 → 007 → 009**, e por fim **011**.

## 8. ADRs

Registrados em `docs/adr/` (índice em `docs/adr/README.md`).

1. `0001` — Backbone congelado + embeddings em vez de fine-tuning (CPU). *aceita*
2. `0002` — Edge publica embeddings, não imagens (privacidade). *aceita*
3. `0003` — Uma instância Postgres para app, Airflow e MLflow. *aceita*
4. `0004` — Inferência em micro-lote pelo Airflow em vez de streaming na API. *aceita*
5. `0005` — Leave-One-Person-Out no FG-NET como estratégia de LOO. *aceita*
6. `0006` — Ponto de operação com recall 0,99 escolhido na validação. *aceita*
7. `0007` — Obtenção dos datasets e o "um comando só". *aceita*
8. `0008` — Teste externo e LOPO no FG-NET são protocolos separados. *aceita*
9. `0009` — Filtro por champion e falhas por evento no batch_inference. *aceita*
10. `0010` — Migrações do banco com executor próprio em shell. *aceita*
11. `0011` — Adaptações da reprodução do paper. *aceita (em parte substituída pela 0012)*
12. `0012` — Hiperparâmetros de treino tirados do código dos autores. *aceita (em parte substituída pela 0013)*
13. `0013` — Número de épocas decidido pela validação. *aceita*

## 9. Pendências

- [x] Confirmar o enquadramento do MLP multitarefa (seção 5). Decidido pelo autor em 2026-12-10: o MLP multitarefa conta como o MLP da lista de modelos comparados (spec 011, R8).
- [x] Aceitar os ADRs 0007, 0008 e 0009 (aceitos em 2026-11-26).
- [x] Aceitar o ADR 0010 (migrações do banco), proposto na spec 010 (aceito em 2026-12-02).
- [x] Aceitar o ADR 0011 (adaptações da reprodução do paper), proposto na spec 004 (aceito em 2026-12-02).
- [x] Medir a RAM real do compose: a máquina de desenvolvimento tem 14 GB, não os 16 GB da referência. Fase A: ~420 MiB em repouso. Sistema completo: pico de 4.355 MiB somados, 3.973 MiB na extração com o edge-sim (spec 010, T16; seção 3).
- [x] Escolher e registrar a cópia pública do FG-NET em `data/README.md` (cópia de Yanwei Fu; hash em `sources.json`).
- [x] Medir o tempo real de extração de embeddings. Extração completa (2026-12-09, perfil `balanced`, 8 threads): FaRL 22.330 imagens em 67 min (5,55 imagens/s); CLIP em 63 min (5,89 imagens/s). *Preliminar (2026-12-09, spec 002 T06): 1,4–2,1 imagens/s no i5-1335U em `power-saver`, ~3–4 h por backbone; repetir com o UTKFace real e o perfil de energia `performance`. Com o perfil `balanced`: 6,0–7,2 imagens/s com 8–10 threads, ~1 h por backbone.*
