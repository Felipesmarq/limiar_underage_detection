# 0004 — Inferência em micro-lote pelo Airflow

Status: aceita · Data: 2026-11-26 · Relacionado: plan 000 §4, contracts/api/openapi.yaml

## Contexto

Os eventos chegam pelo MQTT e precisam de predição. A disciplina exige Airflow no pipeline, e o projeto quer rastrear cada predição até o modelo e o lote que a gerou.

## Decisão

O ingestor só grava eventos. A DAG `batch_inference` roda a cada minuto, busca os pendentes, chama `POST /v1/predict/batch` e grava `ml.prediction` e `ml.prediction_head`, ligadas a um `ml.inference_batch`.

## Alternativas consideradas

- **Ingestor chama a API a cada mensagem** — latência de segundos, mas acopla transporte e inferência e deixa o Airflow fora do caminho em tempo real.
- **A API assina o MQTT** — mistura servir modelo com consumir fila.

## Consequências

- A latência do recebimento até a predição fica entre ~1 e ~2 minutos (intervalo da DAG mais o overhead do agendador). O dashboard mostra isso como métrica (p50/p95), não como defeito.
- Reprocessar com outro modelo é só rodar a DAG de novo.
- Um evento ruim não pode travar a fila. Ver ADR 0009.
