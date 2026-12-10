# 007 — Pipeline no Airflow (quatro DAGs)

Status: **concluída** · Depende de: 001, 002, 003, 004 (comandos de dados e treino), 006 (eventos em `raw.*`), 008 (API), 010 (compose), ADRs 0004, 0007, 0009 e 0013, constituição Art. 1 e 6 · Fecha o caminho de ponta a ponta (spec 010, CA-B1)

## 1. Por quê

O Airflow é exigência da disciplina e o maestro do projeto (plano 000, §4). Ele faz:

- **No primeiro `docker compose up`:** bootstrap → extração → treino → champion, sem intervenção (ADR 0007).
- **Durante a operação:** inferência em micro-lote a cada minuto sobre os eventos do ingestor (ADR 0004), com falhas isoladas por evento (ADR 0009).

## 2. Histórias

- **H1 — Avaliador.** Coloco os datasets em `data/raw/`, rodo `docker compose up` e, sem fazer mais nada, o sistema chega a ter um champion e predições aparecendo.
- **H2 — Dev.** Se eu reiniciar o compose com tudo já processado, as DAGs reconhecem o trabalho feito e não refazem horas de extração e treino.
- **H3 — Operação.** Os eventos dos totens viram predições em `ml.prediction` em cerca de 1 minuto. Um evento ruim é marcado como falha e não trava a fila.

## 3. Requisitos

### DAGs (Airflow 3.4, Task SDK)

- **R1 — `bootstrap_dataset`.** `schedule="@once"`. Roda o bootstrap da spec 001 e publica o Asset `limiar/ml/bootstrap_sample`.
- **R2 — `extract_embeddings`.** Disparada pelo Asset do bootstrap. Extrai FaRL e depois CLIP, em sequência, para limitar a memória (spec 002). O cache por hash torna uma rodada repetida quase instantânea. Publica `limiar/ml/bootstrap_embedding`.
- **R3 — `train_models`.** Disparada pelo Asset dos embeddings, ou à mão. Etapas, em ordem:
  1. `classicos`: experimentos 01–03 (spec 003);
  2. `paper`: experimentos 04–06 (spec 004);
  3. `protocolo_b`: LOPO de m0 e F;
  4. `registrar_promover`;
  5. `hipoteses`: a tabela H1–H5.

  Publica `limiar/mlflow/limiar-multitask`.
- **R4 — Idempotência.** Cada etapa de treino confere no MLflow se já existe resultado completo para os **mesmos pesos dos embeddings** e a **mesma configuração**. Se existe, pula. O `dag_run.conf` `{"forcar": true}` força a refação.
- **R5 — Promoção.** O candidato é a seed com maior `val.h18.f2_op` da configuração `LIMIAR_CHAMPION_CONFIG` (padrão `F`), na rodada mais recente com dados reais. A promoção:
  - registra o candidato em `limiar-multitask`, se ainda não estiver;
  - move o alias `champion` para a versão com o **maior F2@18 de validação entre todas as versões registradas daquela configuração**, e não só entre o candidato novo e o champion da vez;
  - grava o motivo, com a lista das versões e dos valores, nas tags da versão.

  Nenhum dado de teste entra na decisão (Art. 4).

  *Correção de 2026-12-09:* a primeira versão comparava só o candidato com o champion atual. Assim, a v2 (rodada 2, F2@18 de validação 0,733) virou champion porque ainda não havia nenhum, embora a v1 (rodada 1, 0,839) fosse melhor. Com a v2, o limiar da cabeça 18 ficou em ~1e-7, e quase todas as pessoas eram classificadas como menores. Com a regra corrigida, a v1 voltou a ser o champion.
- **R6 — `batch_inference`.** A cada minuto, com uma execução por vez:
  1. lê o backbone e o hash do champion em `GET /v1/model`. Se der 503, termina sem erro (ainda não há champion);
  2. busca até 256 eventos de `ml.v_pending_event` daquele backbone e hash (ADR 0009) e abre um `ml.inference_batch` com status `running`;
  3. chama `POST /v1/predict/batch`:
     - **200:** grava `ml.prediction` e `ml.prediction_head` de forma idempotente (`ON CONFLICT DO NOTHING`), com `latency_ms` = predição − `received_at`, e marca o lote como `success`;
     - **422:** grava os itens de `invalid_items` em `ml.prediction_failure`, marca o lote como `failed` e segue com os demais eventos;
     - **409 ou 503:** o champion mudou no meio; marca `failed` e para;
  4. repete até 8 lotes por execução.

### Compose (spec 010, T13)

- **R7 — Serviços.**
  - `airflow-init`: roda `airflow db migrate` uma vez;
  - `airflow-apiserver`: interface e API em `127.0.0.1:${LIMIAR_AIRFLOW_PORT:-8080}`;
  - `airflow-scheduler`: LocalExecutor, onde as tarefas rodam;
  - `airflow-dag-processor`.

  Configuração:
  - banco `airflow` na instância Postgres compartilhada (ADR 0003);
  - DAGs despausadas ao serem criadas e sem exemplos;
  - autenticação simples com todos admin, porque a porta só abre em 127.0.0.1.
- **R8 — Imagem.**
  - base `apache/airflow:3.4.0-python3.11`;
  - um venv separado (`/opt/limiar-venv`) com as dependências do projeto (PyTorch CPU etc.), para não conflitarem com as do Airflow;
  - as tarefas chamam os comandos do projeto por esse venv;
  - o código (`src/`) e as DAGs (`dags/`) são montados para leitura;
  - o volume `data/` é montado com escrita, porque o bootstrap escreve nele.
- **R9 — Memória.** O total do Airflow fica em ~3 GB (plan 010, §5). O treino no Airflow usa `LIMIAR_TRAIN_WORKERS` processos (padrão 2).

## 4. Critérios de aceite

| ID | Critério |
|---|---|
| CA1 | As 4 DAGs importam sem erro na imagem do Airflow, com os schedules e os Assets do R1–R6 |
| CA2 | `batch_inference`, com a API de verdade (champion falso) e o Postgres descartável: eventos pendentes viram predições com cabeças e latência; um evento não normalizado vai para `ml.prediction_failure` sem travar os outros; uma segunda execução não duplica nada; eventos de outro backbone ficam pendentes |
| CA3 | Promoção com MLflow em SQLite: sem champion, promove; com um candidato pior, mantém o atual; com um melhor, troca |
| CA4 | Idempotência: com os resultados já no MLflow, cada etapa de `train_models` pula (testado com runs sintéticos) |
| CA5 | No compose, os 4 serviços do Airflow ficam saudáveis; `bootstrap_dataset` e `extract_embeddings` rodam sozinhos e terminam com sucesso; `train_models` pula o que já existe e promove o champion; a API passa a `ok`; `batch_inference` grava predições dos eventos do edge-sim |
