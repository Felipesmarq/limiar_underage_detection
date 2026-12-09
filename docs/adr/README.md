# ADRs — registro de decisões

Toda decisão com alternativa razoável vira um ADR (constituição, Art. 9.3). As justificativas do relatório SBC saem daqui.

- Nome do arquivo: `NNNN-titulo-curto.md`, numeração sequencial.
- Status: `proposta` → `aceita` (ou `rejeitada`). Um ADR aceito não é editado: quem muda a decisão escreve outro ADR e marca o antigo como `substituída por NNNN`.
- Use o modelo em [`0000-modelo.md`](0000-modelo.md).

| ADR | Título | Status |
|---|---|---|
| [0001](0001-backbone-congelado-embeddings.md) | Backbone congelado + embeddings em vez de fine-tuning | aceita |
| [0002](0002-edge-publica-embeddings.md) | Edge publica embeddings, não imagens | aceita |
| [0003](0003-uma-instancia-postgres.md) | Uma instância Postgres para app, Airflow e MLflow | aceita |
| [0004](0004-inferencia-micro-lote-airflow.md) | Inferência em micro-lote pelo Airflow | aceita |
| [0005](0005-leave-one-person-out-fgnet.md) | Leave-One-Person-Out no FG-NET como LOO | aceita |
| [0006](0006-ponto-operacao-recall-99.md) | Ponto de operação com recall 0,99 escolhido na validação | aceita |
| [0007](0007-obtencao-dos-datasets.md) | Obtenção dos datasets e o "um comando só" | aceita |
| [0008](0008-papel-do-fgnet.md) | Teste externo e LOPO no FG-NET são protocolos separados | aceita |
| [0009](0009-falhas-por-evento-batch-inference.md) | Filtro por champion e falhas por evento no batch_inference | aceita |
| [0010](0010-migracoes-do-banco.md) | Migrações do banco com executor próprio em shell | aceita |
| [0011](0011-adaptacoes-da-reproducao.md) | Adaptações da reprodução do paper | aceita (em parte substituída pela 0012) |
| [0012](0012-hiperparametros-do-codigo-dos-autores.md) | Hiperparâmetros de treino tirados do código dos autores | aceita (em parte substituída pela 0013) |
| [0013](0013-epocas-pela-validacao.md) | Número de épocas decidido pela validação | aceita |
