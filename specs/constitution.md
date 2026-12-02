# Constituição do projeto Limiar

> Nome provisório: **Limiar**, de "limiar de idade" (*threshold*). Pode ser trocado.
>
> Projeto individual da disciplina de Aprendizado de Máquina (CESAR School, unidade 2).
> Releitura de *"Underage Detection through a Multi-Task and MultiAge Approach for Screening Minors in Unconstrained Imagery"* (Gaul et al., 2025), com pipeline completo de MLOps.

Este documento reúne as regras que valem para **todas** as specs, planos e tarefas do repositório. Se uma spec contrariar a constituição, a constituição vence. Para mudar uma regra daqui, é preciso registrar um ADR em `docs/adr/` explicando o motivo.

---

## Artigo 1 — Tudo roda localmente, em CPU, com um comando

1. A solução sobe inteira com `docker compose up`, sem nenhum passo manual depois.
2. Nenhum componente depende de GPU, de serviço em nuvem ou de API paga. O hardware de referência é um notebook com 16 GB de RAM e sem placa de vídeo dedicada.
3. Todo sistema "embarcado" é simulado em container. Não existe hardware físico no projeto.
4. O orçamento de memória do `docker compose` completo é de **até 8 GB** (ver `specs/000-arquitetura/plan.md`). Um componente novo que estoure esse orçamento precisa de um ADR.

## Artigo 2 — Privacidade desde o projeto

1. **Nenhuma imagem de rosto sai do edge.** O edge simulado publica no MQTT apenas embeddings (vetores numéricos) e metadados técnicos.
2. Nenhum serviço do caminho em tempo real (broker, ingestor, banco, API, dashboard) recebe ou guarda imagens.
3. As imagens dos datasets públicos ficam só no volume local de dados. Elas **nunca** entram no git, porque as licenças (ex.: UTKFace, uso não comercial) não permitem redistribuição.
4. A licença e a origem de cada dataset ficam registradas em `data/README.md`.
5. O sistema é um **experimento acadêmico**, não um produto de verificação de idade. O relatório discute os limites éticos do uso de estimativa facial de idade em menores, incluindo a motivação declarada no paper original.

## Artigo 3 — Contratos primeiro

1. Os contratos em `contracts/` são a fonte da verdade da comunicação entre componentes:
   - `contracts/mqtt/` define tópicos e payloads (JSON Schema).
   - `contracts/db/` define o banco (DDL do PostgreSQL): `00_databases.sql` cria os bancos e `01_schema.sql` o schema da aplicação.
   - `contracts/api/openapi.yaml` define a API de inferência (OpenAPI 3.1).
2. Todo código que produz ou consome uma mensagem, tabela ou endpoint deve seguir o contrato. Testes validam isso.
3. Uma mudança que quebra compatibilidade incrementa a versão: `schema_version` no MQTT, prefixo `/v1` na API, migração numerada no banco.

## Artigo 4 — Métricas definidas antes dos experimentos

As métricas abaixo ficam fixadas **antes** de qualquer treino e não mudam depois que os resultados forem vistos.

| Tarefa | Métrica principal | Métricas de apoio |
|---|---|---|
| Regressão de idade | MAE (anos) | RMSE; MAE por faixa etária (0–12, 13–17, 18–21, 22+) |
| Detecção de menoridade (cada limiar *k* ∈ {12, 13, 15, 16, 18, 21}) | **F2 no ponto de operação com recall = 0,99** (taxa de falso adulto = 1%) | Precisão e especificidade no mesmo ponto; PR-AUC; recall, precisão e F2 com limiar 0,5 |

- **Falso adulto** é um menor classificado como adulto. Esse é o erro mais grave, por isso o ponto de operação prioriza recall.
- O limiar de decisão de cada cabeça é escolhido **só no conjunto de validação** e depois aplicado sem ajuste ao teste.
- Os conjuntos de teste (UTKFace-teste e FG-NET) são avaliados **uma única vez por modelo final**. Nenhum hiperparâmetro é escolhido olhando para eles.

## Artigo 5 — Validação sem vazamento

1. **FG-NET:** toda divisão é feita por pessoa. O protocolo de Leave-One-Out é *Leave-One-Person-Out* (82 pessoas). Fotos da mesma pessoa nunca ficam ao mesmo tempo em treino e teste.
2. **UTKFace:** o dataset não traz identificador de pessoa. A divisão é estratificada por faixa etária e a limitação de possíveis repetições de identidade fica registrada no relatório.
3. O pré-processamento que aprende algo dos dados (padronização, PCA, reamostragem) é ajustado **dentro de cada fold**, via `sklearn.pipeline.Pipeline`, e nunca no dataset inteiro.
4. Seeds fixas (`SEED=42`) em numpy, torch, sklearn e Optuna.

## Artigo 6 — Todo número tem um run no MLflow

1. Todo treino, comparação e busca de hiperparâmetros é registrado no MLflow, com parâmetros, métricas, artefatos (matrizes de confusão, curvas PR, gráficos de resíduos) e modelo.
2. Experimentos obrigatórios: `01-baseline`, `02-comparacao-modelos`, `03-otimizacao-hiperparametros`, `04-multitarefa` (reprodução do paper), `05-cabecas-13-16` (contribuição a) e `06-backbone-clip` (contribuição b).
3. Nenhum número entra no relatório sem o `run_id` correspondente anotado.
4. O modelo servido pela API é sempre o que tem o alias `champion` no Model Registry.

## Artigo 7 — Reprodutibilidade

1. Versões de pacotes e imagens Docker fixadas (sem `latest`).
2. PyTorch instalado na variante CPU (`--index-url https://download.pytorch.org/whl/cpu`).
3. Os embeddings dos datasets são extraídos uma vez e guardados com o hash dos pesos do backbone. Se o hash mudar, a extração é refeita.
4. Notebooks só leem dados já preparados pelo pipeline. Eles não são o pipeline.

## Artigo 8 — Escopo enxuto (projeto individual)

| Núcleo (obrigatório) | Extra (só se sobrar tempo) |
|---|---|
| UTKFace (treino, validação, k-fold, EDA) | CLAP2016 (idade aparente) |
| FG-NET (teste externo + Leave-One-Person-Out) | Upload de imagem no dashboard para demonstração |
| Backbones FaRL e CLIP ViT-B/16 | Terceiro backbone |
| Cabeças 12, 15, 18, 21 + contribuição 13 e 16 | |

Um item extra só entra depois que todo o núcleo estiver funcionando de ponta a ponta.

## Artigo 9 — Fluxo de SDD

1. Cada componente tem uma pasta `specs/NNN-nome/` com:
   - `spec.md` — **o quê** e **por quê**: histórias, requisitos e critérios de aceite verificáveis.
   - `plan.md` — **como**: decisões técnicas e arquivos afetados.
   - `tasks.md` — lista ordenada de tarefas pequenas, cada uma com critério de pronto.
2. A ordem é sempre spec → plan → tasks → código. Código sem spec correspondente não entra.
3. Toda decisão com alternativa razoável vira ADR em `docs/adr/NNNN-titulo.md` e alimenta a seção de justificativas do relatório SBC.
