# 0002 — Edge publica embeddings, não imagens

Status: aceita · Data: 2026-11-26 · Relacionado: constituição Art. 2, contracts/mqtt/

## Contexto

Rostos, sobretudo de menores, são dados sensíveis. O sistema simula totens que capturam rostos e mandam o resultado para um backend.

## Decisão

O `edge-sim` é o único componente que vê imagens. Ele detecta o rosto, extrai o embedding e publica só o vetor e metadados técnicos. O contrato MQTT tem `additionalProperties: false`, então um campo de imagem faz a mensagem ser rejeitada.

## Alternativas consideradas

- **Publicar a imagem e extrair no backend** — centraliza o modelo, mas leva o dado sensível para broker, banco e logs.
- **Publicar só a predição final** — protege ainda mais, mas tira do pipeline central a troca de modelo (champion) e a inferência em lote.

## Consequências

- Nenhum serviço do caminho em tempo real guarda imagem, o que simplifica a discussão ética do relatório.
- O edge precisa do mesmo backbone e dos mesmos pesos do champion (ver ADR 0009).
- Embeddings ainda podem carregar informação de identidade. O relatório deve mencionar isso, sem tratar o vetor como anônimo.
