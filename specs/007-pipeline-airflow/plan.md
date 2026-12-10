# 007 — Pipeline no Airflow: plano

Status: **aprovada** · Spec: [`spec.md`](spec.md)

## 1. Arquivos

| Arquivo | Responsabilidade |
|---|---|
| `src/limiar/pipeline/batch_inference.py` | R6: laço de lotes, gravação idempotente e falhas por evento. O cliente da API é injetável (HTTP de verdade ou `TestClient`) |
| `src/limiar/pipeline/promote.py` | R5: candidato, registro e alias com o motivo |
| `src/limiar/pipeline/train_steps.py` | R3 e R4: cada etapa confere no MLflow se já foi feita e chama os comandos das specs 003 e 004 |
| `dags/limiar_dags.py` | As 4 DAGs (Task SDK do Airflow 3: `@dag`, `@task.bash`, `Asset`) |
| `infra/airflow/Dockerfile`, `infra/airflow/limiar-py` | Imagem com o venv do projeto e o atalho que chama o Python desse venv |
| `docker-compose.yml` | `airflow-init`, `airflow-apiserver`, `airflow-scheduler`, `airflow-dag-processor` |
| `tests/db/test_batch_inference.py`, `tests/integration/test_promote.py`, `tests/integration/test_train_steps.py` | CA2–CA4 |

## 2. Decisões

- **Tarefas como comandos (`@task.bash`).** A DAG só orquestra. Toda lógica está em `src/limiar/` e é testada sem Airflow. As tarefas chamam `limiar-py -m …`, ou seja, o Python do venv do projeto, com `PYTHONPATH` apontando para o `src/` montado. O Airflow e o projeto ficam com dependências separadas.
- **Assets em vez de sensores.** No Airflow 3, `schedule=[Asset(...)]` encadeia as DAGs pelo dado produzido. É o mecanismo previsto no ADR 0007.
- **Guardas de idempotência por consulta ao MLflow.** "Feito" é existir, para os mesmos `backbone_weights_sha256`, a configuração e os dados reais:
  - `classicos`: um run `final` por tarefa no experimento 03;
  - `paper`: um run-pai de cada uma das 9 configurações com o `max_epochs` atual (ADR 0013);
  - `protocolo_b`: os runs `m0-lopo` e `F-lopo`.

  Na dúvida, a etapa roda: refazer custa tempo, e pular por engano custaria um resultado errado.
- **Promoção só pela validação.** Concorrem todas as versões registradas da configuração (tag `config`). Cada uma é avaliada pelo `val.h18.f2_op` do seu run de origem; em empate, vence a versão mais nova. Versões de outra configuração ficam fora, porque o edge-sim usa um backbone só. Os números de teste não entram (Art. 4).
- **`batch_inference` com `max_active_runs=1` e `catchup=False`.** Duas execuções nunca disputam a mesma fila. Mesmo se disputassem, a restrição `uq_prediction_event_model` impediria duplicatas.
- **Memória.** `airflow-apiserver` com 1 worker (512m), `airflow-dag-processor` (384m) e `airflow-scheduler` (2g, onde rodam as tarefas): ~2,9 GB no total. A extração (~1,7 GB) e o treino com 2 processos (~1,1 GB) cabem.
- **Usuário.** Os containers do Airflow rodam com `LIMIAR_UID:0`. Os arquivos que o bootstrap escreve em `data/` ficam do usuário do host (spec 010, R10).
