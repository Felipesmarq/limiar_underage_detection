# 0006 — Ponto de operação com recall 0,99 escolhido na validação

Status: aceita · Data: 2026-11-26 · Relacionado: constituição Art. 4

## Contexto

O erro mais grave é o falso adulto: um menor classificado como adulto. Um limiar fixo de 0,5 não controla essa taxa.

## Decisão

Para cada cabeça *k*, o limiar de probabilidade (`operating_threshold`) é o **maior** valor que ainda dá recall ≥ 0,99 no conjunto de **validação**. Ele é gravado junto com o modelo e aplicado sem ajuste no teste e em produção. A métrica principal é o F2 nesse ponto.

## Alternativas consideradas

- **Limiar 0,5** — reportado como métrica de apoio, mas sem garantia de recall.
- **Escolher o limiar no teste** — vazamento; proibido pelo Art. 4.
- **Maximizar F2 sem restrição de recall** — pode aceitar uma taxa de falso adulto alta demais.

## Consequências

- O recall no teste pode ficar abaixo de 0,99. Essa diferença é um resultado a discutir, não um erro a corrigir.
- Cabeças com poucos positivos na validação (13, 15 e 16 anos, faixa rara no UTKFace) terão limiar instável. O relatório deve mostrar quantos positivos havia em cada cabeça.
