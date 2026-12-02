# 0005 — Leave-One-Person-Out no FG-NET como estratégia de LOO

Status: aceita · Data: 2026-11-26 · Relacionado: constituição Art. 5.1, ADR 0008

## Contexto

A disciplina exige Leave-One-Out. O FG-NET tem cerca de mil fotos de 82 pessoas, várias por pessoa em idades diferentes. Deixar uma foto de fora por vez colocaria fotos da mesma pessoa no treino e no teste.

## Decisão

O LOO é feito por pessoa: 82 folds, cada um deixa todas as fotos de uma pessoa de fora. É o protocolo usual na literatura de estimativa de idade com FG-NET.

## Alternativas consideradas

- **LOO por imagem** — vaza identidade e infla os resultados.
- **LOO no UTKFace** — sem identificador de pessoa e com mais de 20 mil imagens, seria caro e vazaria identidade do mesmo jeito.

## Consequências

- 82 treinos por modelo. Viável porque os modelos treinam sobre embeddings (ADR 0001).
- `ml.bootstrap_sample.subject_id` é obrigatório no FG-NET (constraint `ck_fgnet_subject`).
