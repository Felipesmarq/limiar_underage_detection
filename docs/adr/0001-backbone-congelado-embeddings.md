# 0001 — Backbone congelado + embeddings em vez de fine-tuning

Status: aceita · Data: 2026-11-26 · Relacionado: specs/000-arquitetura/plan.md §1, specs/002

## Contexto

O hardware de referência é um notebook sem GPU (constituição, Art. 1.2). Ajustar um ViT-B/16 inteiro em CPU, por vários experimentos e folds, levaria dias. O paper reproduzido também usa um backbone pré-treinado com cabeças leves por cima.

## Decisão

FaRL e CLIP ViT-B/16 ficam congelados. Cada imagem vira um embedding de 512 dimensões uma única vez, guardado com o hash dos pesos (Art. 7.3). Todo o treino (modelos clássicos e MLP multitarefa) acontece sobre esses vetores.

## Alternativas consideradas

- **Fine-tuning completo** — inviável em CPU no prazo da disciplina.
- **Fine-tuning parcial (últimos blocos)** — ainda exige passar cada imagem pelo backbone a cada época, e o ganho não justificaria o custo aqui.
- **Backbone menor (ex.: ResNet-18 treinada do zero)** — afasta o projeto do paper e piora a qualidade dos embeddings.

## Consequências

- O treino de cada modelo leva minutos, o que viabiliza k-fold, LOPO e Optuna.
- O teto de qualidade fica preso aos embeddings. Isso precisa aparecer nas limitações do relatório.
- Trocar o backbone (contribuição b) só exige uma nova extração, sem mexer nos modelos.
