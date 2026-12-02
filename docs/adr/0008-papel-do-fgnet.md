# 0008 — Teste externo e LOPO no FG-NET são protocolos separados

Status: aceita · Data: 2026-11-26 · Relacionado: constituição Art. 4 e 5.1, ADR 0005

## Contexto

O FG-NET aparece em dois papéis:

- **teste externo**: avaliado uma única vez por modelo final (Art. 4);
- **Leave-One-Person-Out**: treina em 81 pessoas e testa na 82ª (Art. 5.1, ADR 0005).

Se o LOPO servir para escolher hiperparâmetros, o FG-NET deixa de ser um teste externo limpo.

## Decisão

São dois protocolos, com números reportados em tabelas separadas:

| Protocolo | Treino | Avaliação | Hiperparâmetros |
|---|---|---|---|
| **A — Generalização entre datasets** | UTKFace (treino) | FG-NET inteiro, uma vez | Escolhidos só no UTKFace (validação / k-fold) |
| **B — LOPO no FG-NET** | FG-NET menos uma pessoa | A pessoa deixada de fora | **Os mesmos do protocolo A**, sem nenhum ajuste no FG-NET |

O protocolo B não escolhe modelo, limiar nem hiperparâmetro. Ele só mede o desempenho com dados do mesmo domínio. O `operating_threshold` do protocolo B é escolhido dentro de cada fold, num pedaço de validação separado por pessoa das 81 de treino.

## Alternativas consideradas

- **Só o protocolo A** — perde o LOO exigido pela disciplina.
- **Só o protocolo B** — perde o teste externo, que é o resultado mais honesto do projeto.
- **Usar o LOPO para escolher hiperparâmetros** — vaza o teste externo.

## Consequências

- `ml.bootstrap_sample.split = 'external_test'` continua valendo para todo o FG-NET. O LOPO usa `subject_id` e não precisa de outro valor de split.
- O FG-NET tem muito mais menores que adultos, então a precisão nele não é comparável à do UTKFace. O relatório deve mostrar a prevalência de cada cabeça junto com as métricas.
