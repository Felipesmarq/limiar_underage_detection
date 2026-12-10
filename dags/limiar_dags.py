"""As quatro DAGs do Limiar (spec 007; plano 000, §4). Airflow 3, Task SDK.

As DAGs só orquestram: toda a lógica está em src/limiar/ e roda pelo Python do venv do
projeto (`limiar-py`), testada sem Airflow. Encadeamento por Assets (ADR 0007):

    bootstrap_dataset (@once) ──Asset──> extract_embeddings ──Asset──> train_models ──Asset──> (champion)
    batch_inference (a cada minuto): eventos pendentes → API → ml.prediction (ADRs 0004 e 0009)
"""

from __future__ import annotations

from datetime import datetime, timedelta

from airflow.sdk import Asset, dag, task

BOOTSTRAP_SAMPLE = Asset("limiar://ml/bootstrap_sample")
BOOTSTRAP_EMBEDDING = Asset("limiar://ml/bootstrap_embedding")
CHAMPION = Asset("limiar://mlflow/limiar-multitask")
START = datetime(2026, 1, 1)
PY = "limiar-py -m"
COMMON = {"start_date": START, "catchup": False, "tags": ["limiar"]}


@dag(dag_id="bootstrap_dataset", schedule="@once", description="Spec 001: datasets de data/raw/ → ml.bootstrap_sample",
     **COMMON)
def bootstrap_dataset():
    @task.bash(outlets=[BOOTSTRAP_SAMPLE], retries=0)
    def bootstrap() -> str:
        return f"{PY} limiar.bootstrap.run"

    bootstrap()


@dag(dag_id="extract_embeddings", schedule=[BOOTSTRAP_SAMPLE], max_active_runs=1,
     description="Spec 002: embeddings FaRL e CLIP (cache por hash dos pesos)", **COMMON)
def extract_embeddings():
    @task.bash(retries=1)
    def farl() -> str:
        return f"{PY} limiar.embeddings.extract --backbone farl-vit-b16 --threads 4"

    @task.bash(outlets=[BOOTSTRAP_EMBEDDING], retries=1)
    def clip() -> str:
        return f"{PY} limiar.embeddings.extract --backbone clip-vit-b16 --threads 4"

    farl() >> clip()  # em sequência: um modelo de cada vez na memória


@dag(dag_id="train_models", schedule=[BOOTSTRAP_EMBEDDING], max_active_runs=1,
     description="Specs 003 e 004: experimentos 01–06, protocolo B, promoção do champion e hipóteses", **COMMON)
def train_models():
    def step(name: str, dag_run=None) -> str:
        force = " --forcar" if dag_run is not None and (dag_run.conf or {}).get("forcar") else ""
        return f"{PY} limiar.pipeline.train_steps --etapa {name}{force}"

    @task.bash
    def classicos(dag_run=None) -> str:
        return step("classicos", dag_run)

    @task.bash
    def paper(dag_run=None) -> str:
        return step("paper", dag_run)

    @task.bash
    def protocolo_b(dag_run=None) -> str:
        return step("protocolo_b", dag_run)

    @task.bash(outlets=[CHAMPION])
    def registrar_promover(dag_run=None) -> str:
        return step("registrar_promover", dag_run)

    @task.bash
    def hipoteses(dag_run=None) -> str:
        return step("hipoteses", dag_run)

    classicos() >> paper() >> protocolo_b() >> registrar_promover() >> hipoteses()


@dag(dag_id="batch_inference", schedule=timedelta(minutes=1), max_active_runs=1, dagrun_timeout=timedelta(minutes=10),
     description="Eventos pendentes → POST /v1/predict/batch → ml.prediction (ADRs 0004 e 0009)", **COMMON)
def batch_inference():
    @task.bash(retries=0)
    def inferir(run_id=None) -> str:
        return f"{PY} limiar.pipeline.batch_inference --dag-run-id '{run_id}'"

    inferir()


bootstrap_dataset()
extract_embeddings()
train_models()
batch_inference()
