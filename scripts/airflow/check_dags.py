"""Spec 007, CA1: as DAGs importam e têm os schedules e Assets esperados.

Roda dentro da imagem do Airflow:
    docker run --rm -v "$PWD/dags:/opt/airflow/dags:ro" -v "$PWD/scripts:/opt/limiar/scripts:ro" \
        limiar/airflow:3.4.0-limiar0.1.0 python /opt/limiar/scripts/airflow/check_dags.py
"""

import sys

from airflow.models.dagbag import DagBag

EXPECTED = {
    "bootstrap_dataset": (["bootstrap"], {"limiar://ml/bootstrap_sample"}),
    "extract_embeddings": (["farl", "clip"], {"limiar://ml/bootstrap_embedding"}),
    "train_models": (["classicos", "paper", "protocolo_b", "registrar_promover", "hipoteses"],
                     {"limiar://mlflow/limiar-multitask"}),
    "batch_inference": (["inferir"], set()),
}

bag = DagBag(dag_folder="/opt/airflow/dags")
ok = not bag.import_errors
print("erros de import:", bag.import_errors or "nenhum")
for dag_id, (tasks, outlets) in EXPECTED.items():
    dag = bag.dags.get(dag_id)
    if dag is None:
        print(f"FALTA a DAG {dag_id}")
        ok = False
        continue
    got_tasks = [t.task_id for t in dag.tasks]
    got_out = {str(o.uri) for t in dag.tasks for o in (getattr(t, "outlets", None) or [])}
    tt = type(dag.timetable).__name__
    good = got_tasks == tasks and got_out == outlets
    ok &= good
    print(f"{'ok ' if good else 'ERRO'} {dag_id}: {tt}, tarefas={got_tasks}, saídas={sorted(got_out)}")
sys.exit(0 if ok else 1)
