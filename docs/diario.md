# Diário de desenvolvimento

> **Regra: append-only.** Entrada nova entra só no fim do arquivo. Nada do que já está escrito é editado ou apagado; uma correção vira uma entrada nova que aponta para a antiga. Cada entrada cobre uma spec ou etapa e tem quatro partes: **Resumo**, **Como foi feito**, **Prova de que foi feito** e **Relação com o artigo** (Gaul et al., arXiv 2506.10689; ver [docs/paper/metodo.md](paper/metodo.md)). Só entram fatos verificáveis; o que ainda não foi provado é marcado como tal.

---

## Spec 000 — Constituição, arquitetura e contratos v1

**Resumo.** São as regras do projeto: tudo em CPU, até 8 GB, um comando só, privacidade (o edge publica embedding, nunca imagem), métricas fixadas antes dos experimentos e contratos como fonte da verdade. A arquitetura liga o edge simulado, o MQTT, o ingestor, o Postgres, o Airflow, o MLflow, a API e o dashboard. Os contratos v1 cobrem MQTT, banco e OpenAPI.

**Como foi feito.**
- Revisão da [constituição](../specs/constitution.md), do [plano 000](../specs/000-arquitetura/plan.md) e dos contratos em [contracts/](../contracts/).
- Correções registradas em [contracts/CHANGELOG.md](../contracts/CHANGELOG.md):
  - tabela `ml.prediction_failure`;
  - a view de pendentes passou a excluir eventos com falha;
  - `weights_sha256` obrigatório na API;
  - `invalid_items` nos erros 422;
  - `UNIQUE` em `raw.device_status`;
  - armadilhas de implementação no README do MQTT.
- ADRs [0001–0009](adr/README.md), com destaque para:
  - [0007](adr/0007-obtencao-dos-datasets.md): datasets colocados em `data/raw/` antes do primeiro `up`;
  - [0008](adr/0008-papel-do-fgnet.md): teste externo e LOPO no FG-NET são protocolos separados;
  - [0009](adr/0009-falhas-por-evento-batch-inference.md): filtro pelo champion e falhas registradas por evento.

**Prova de que foi feito.**
- **Commit:** `cf85204` (estrutura inicial, com constituição, arquitetura, contratos, ADRs e spec 010).
- **Banco:** DDL aplicado num `postgres:16-alpine` descartável. Um teste funcional confirmou a deduplicação de status (1 linha), o filtro de pendentes por backbone (2) e a exclusão depois de uma falha (1).
- **MQTT:** os exemplos validados com `jsonschema` 4.19. O válido passa e o inválido é recusado só por `image_b64`. O embedding de exemplo tem 512 dimensões e norma 0,9999999.
- **OpenAPI:** faz parse, 24 referências resolvem e 21 schemas são JSON Schema válidos.
- **Não provado:** a validação OpenAPI completa ficou para a spec 008.

**Relação com o artigo.**
- Sustenta o método: o embedding de 512 dimensões do FaRL é a unidade que trafega pelo sistema (ADR 0001/0002).
- As cabeças 12, 15, 18 e 21 (mais 13 e 16, contribuição a) estão no banco e na API, com p_T = P(idade < T).
- O `operating_threshold` é escolhido para recall 0,99.
- **Diverge** do paper: o limiar é escolhido na validação, não no teste ([ADR 0006](adr/0006-ponto-operacao-recall-99.md)). O paper não tem pipeline de MLOps; isso é contribuição do projeto.

---

## Spec 010, Fase A — Compose esqueleto

**Resumo.** O esqueleto do compose: Postgres 16, `db-migrate`, Mosquitto 2 e MLflow 3. É o que os experimentos precisam para registrar runs.

**Como foi feito.**
- **Especificação:** [spec](../specs/010-conteinerizacao/spec.md), [plan](../specs/010-conteinerizacao/plan.md) e [tasks](../specs/010-conteinerizacao/tasks.md).
- **Migrações:** executor próprio em shell que registra o SHA-256 de cada arquivo ([ADR 0010](adr/0010-migracoes-do-banco.md)).
- **Implementação:** feita numa sessão paralela, num worktree.
- **Versões:** `postgres:16.16-alpine`, `eclipse-mosquitto:2.1.4-alpine`, `python:3.11.18-slim`, `mlflow==3.18.0` e `psycopg2-binary==2.9.13`.
- **Desvios registrados no plan 010:**
  - o executor de jobs do MLflow 3.18 consumia ~1,9 GB e estourava o limite de 512m; desligado, o MLflow fica em ~370 MB;
  - foi preciso configurar `--allowed-hosts`;
  - o `mlflow` passou a depender do `db-migrate`, porque o `up --wait` do Compose v5.7 exige isso.

**Prova de que foi feito.**
- **Commits:** `ac3d357`, `8a4d2b6`, `13b0d1a`, `980fa13`, `e7b1b8f`, `d5fefc4`, `06346d3`, `521c547` e `050ddb2`.
- **Fumaça:** `scripts/smoke/010_fase_a.sh` passou duas vezes seguidas, do zero, cobrindo CA-A1 a CA-A11, segundo o relatório da sessão que implementou. Depois da junção na `main`, foi verificado só que o `docker compose config` é válido; o script não rodou de novo.
- **Memória:** a Fase A em repouso usa ~420 MiB, registrado no plan 000.
- **Para reproduzir:** `bash scripts/smoke/010_fase_a.sh`.
- **Não provado:** a Fase B (CA-B1 a CA-B3).

**Relação com o artigo.** Não implementa o método. Sustenta a rastreabilidade dos experimentos que o reproduzem (MLflow, Art. 6).

---

## Spec 004 — Reprodução do paper (T01–T10)

**Resumo.** É o MLP multitarefa do paper sobre embeddings congelados. Inclui o baseline só de idade (modelo 0), os modelos D e F, as ablações, as cabeças 13 e 16 e o CLIP no lugar do FaRL. São 9 configurações × 5 seeds, com 5 hipóteses fixadas antes dos experimentos.

**Como foi feito.**
- **Paper:** lido e resumido em [docs/paper/metodo.md](paper/metodo.md), com o grau de confiança de cada item. O arquivo de configuração do código dos autores deu 404.
- **Especificação:** [spec](../specs/004-multitarefa-paper/spec.md), [plan](../specs/004-multitarefa-paper/plan.md) e [tasks](../specs/004-multitarefa-paper/tasks.md).
- **Código** em [src/limiar/](../src/limiar/):
  - `models/multitask.py`, `training/losses.py`, `training/sampling.py` e `training/trainer.py`;
  - `evaluation/operating_point.py`, `evaluation/metrics.py` e `evaluation/plots.py`;
  - `serving/pyfunc.py` e `experiments/run.py`.
- **Treino** determinístico: 4 threads e `torch.use_deterministic_algorithms`. Leva ~0,15 s por época com 4,2 mil amostras sintéticas.

**Prova de que foi feito.**
- **Commits:** `26ca0b3` (método, ADR 0011 e spec) e `18c4195` (código e testes).
- **Testes:** 46 passando, 43 unitários em ~9 s e 3 de integração.
- **Critérios de aceite:** CA1, CA2 (MAE < 3 e F2@18 > 0,8 nos dados sintéticos), CA3 (mesma seed, mesmos pesos) e CA6 (o modelo recarregado num processo novo dá as mesmas predições).
- **Para reproduzir:** `.venv/bin/pytest` e `python -m limiar.experiments.run --experiment 04-multitarefa --synthetic`.
- **Não provado:** os experimentos com dados reais (T11–T16, CA4, CA5, CA7 e CA8).

**Relação com o artigo.**

Implementa:
- FaRL ViT-B/16 congelado, com embedding de 512 dimensões;
- tronco IND-256 (modelo F) e WS (modelo D, Eq. 1 e 2);
- cabeça de idade com softmax de 102 classes, valor esperado e entropia cruzada (Eq. 3);
- cabeças logísticas com **BCE**, com a focal γ = 2 e o α da Eq. 6 só como ablação;
- amostragem balanceada nas 12 faixas da **Eq. 7**;
- **gap relativo da Eq. 9**;
- ponto de operação com **recall 0,99** e métrica **F2**.

Diverge, com o motivo no [ADR 0011](adr/0011-adaptacoes-da-reproducao.md):
- treino só no UTKFace (~16,6 mil imagens, contra ~300 mil no paper), por escopo e CPU;
- teste no UTKFace e no FG-NET em vez do ASORES e do ASWIFT;
- limiar escolhido na validação;
- sem augmentation, porque os embeddings são extraídos uma vez;
- hiperparâmetros não publicados no paper e fixados por nós: Adam, lr 1e-3, batch 256 e paciência 10;
- gap das cabeças 13 e 16 copiado dos vizinhos.

O baseline usa a decisão do paper, "idade predita < τ".

---

## Spec 001 — Bootstrap do dataset e EDA

**Resumo.** Prepara o UTKFace e o FG-NET a partir de `data/raw/`:
- confere a integridade, extrai e recorta o FG-NET com YuNet;
- divide 70/10/10/10 com folds;
- grava manifesto, banco e relatório;
- gera a EDA com 6 figuras e 2 tabelas.

**Como foi feito.**
- **Especificação:** [spec](../specs/001-dataset-bootstrap-eda/spec.md), [plan](../specs/001-dataset-bootstrap-eda/plan.md) e [tasks](../specs/001-dataset-bootstrap-eda/tasks.md).
- **Código:** [src/limiar/bootstrap/](../src/limiar/bootstrap/), com sources, archives, utkface, fgnet, faces, splits, store e run; [src/limiar/eda/](../src/limiar/eda/); e o notebook [01_eda](../notebooks/01_eda.ipynb).
- **Extração segura:** entradas com `../` são recusadas.
- **Splits:** estratificados pelas faixas da Eq. 7, com seed 42 e independentes da ordem dos arquivos. Os folds são distribuídos em rodízio dentro de cada faixa.
- **SHA-256 "a confirmar":** o bootstrap avisa e registra o hash observado ([ADR 0007](adr/0007-obtencao-dos-datasets.md)).
- **Base comum:** `settings`, `db` e o Postgres descartável dos testes.

**Prova de que foi feito.**
- **Commits:** `55d2609` (base comum) e `69f7c1d` (spec 001).
- **Testes:** 35 testes da 001 passando.
- **Critérios de aceite:** CA1 a CA8, com datasets em miniatura e um detector falso. O CA7 (idempotência no banco) foi verificado no Postgres descartável.
- **Para reproduzir:** `.venv/bin/pytest tests/unit/test_bootstrap_*.py tests/unit/test_eda.py` e `.venv/bin/pytest -m db`.
- **Não provado:** o CA9 (dados reais), porque os datasets ainda não estão em `data/raw/`. A URL do YuNet respondeu (233 KB), mas o hash do arquivo não foi confirmado.

**Relação com o artigo.**
- Sustenta o protocolo de dados: as 12 faixas da Eq. 7 também estratificam os splits.
- A figura 3 (prevalência por limiar) mostra quantos positivos cada cabeça tem, o que limita a estabilidade do recall 0,99.
- **Diverge:** o paper usa o `prepare_alignment.py` do benchmark de Paplhám & Franc e cinco datasets, com limpeza de rótulos. Aqui são só UTKFace e FG-NET, sem limpeza, com recorte YuNet e 25% de margem ([ADR 0011](adr/0011-adaptacoes-da-reproducao.md); limitação registrada na spec 001).

---

## Spec 002 — Extração de embeddings

**Resumo.** Gera os embeddings FaRL e CLIP ViT-B/16 de `ml.bootstrap_sample`, guardados com cache pelo hash dos pesos. O `ImageEncoder` é reutilizável e vai servir também ao simulador de totens (spec 005).

**Como foi feito.**
- **Implementação:** feita por um subagente em paralelo, nos arquivos [spec](../specs/002-extracao-embeddings/spec.md), [src/limiar/embeddings/](../src/limiar/embeddings/) e `weights.json`.
- **Modelo:** só a torre de imagem ViT-B/16 com QuickGELU, via `open_clip.model._build_vision_tower`. O open_clip 4.3.0 não tem `build_model_from_openai_state_dict`. Os pesos carregam com `strict=True`.
- **Pré-processamento** do CLIP e vetores L2-normalizados.
- **Pesos:** baixados com SHA-256. Enquanto não há hash confirmado, o observado fica gravado em `<arquivo>.sha256` ([ADR 0007](adr/0007-obtencao-dos-datasets.md)).
- **Gravação:** upsert por lote, com retomada.

**Prova de que foi feito.**
- **Commit:** `c542cc5`.
- **Testes:** 20 testes da 002 passando, com encoder aleatório e Postgres descartável, mais o teste encadeado 001 → 002: todos os embeddings têm norma 1 e uma segunda rodada extrai 0.
- **Suíte completa:** 103 testes passando.
- **URLs:** responderam ao `curl -I`, com o FaRL em 652 MB e o CLIP em 599 MB.
- **Não provado:**
  - **o download dos pesos foi iniciado e interrompido; o resultado não está confirmado;**
  - os SHA-256 e as licenças;
  - a velocidade real de extração em CPU (CA9);
  - a extração com dados reais.

**Relação com o artigo.**
- Implementa o backbone **FaRL congelado** com o mesmo checkpoint do paper (`FaRL-Base-Patch16-LAIONFace20M-ep16`) e o embedding projetado e normalizado de 512 dimensões (§4.1).
- O CLIP ViT-B/16 é a contribuição b).
- **Diverge:** não há augmentation (recorte, espelho e escala a cada época), porque cada imagem gera um único embedding ([ADR 0001](adr/0001-backbone-congelado-embeddings.md), [ADR 0011](adr/0011-adaptacoes-da-reproducao.md)).

---

## Spec 002 — Pesos reais e medição da extração (corrige a entrada "Spec 002 — Extração de embeddings")

**Resumo.** A entrada anterior da spec 002 registrou o download dos pesos como "iniciado e interrompido; resultado não confirmado". Esta entrada registra o resultado: os três pesos foram baixados e conferidos, e o carregamento do FaRL teve de ser corrigido. A velocidade da extração em CPU foi medida com dois perfis de energia.

**Como foi feito.**
- **Download:** pelo próprio código do projeto (`ensure_weights` e `ensure_model`), das URLs versionadas, para `data/models/`, que fica fora do git.

  | Modelo | Tamanho | SHA-256 |
  |---|---|---|
  | FaRL ep16 | 652.165.542 bytes | `67b4d6bcad0cd4bdaa302741e05e92eb82ecb334ef92446555b3abd3e3cd3862` |
  | CLIP ViT-B/16 | 598.599.478 bytes | `52bdba61c0cb19e034fc891b15e6f15291d4c06dcceae69b772776c7bc9f8b35` |
  | YuNet 2023mar | 232.589 bytes | `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4` |

  Os hashes foram copiados para `src/limiar/embeddings/weights.json`, `src/limiar/bootstrap/sources.json` e `data/README.md`.
- **Correção do FaRL:** o checkpoint traz em `visual.*` a cabeça de *masked image modeling* do pré-treino (`mask_token`, `lm_transformer.*`, `ln_lm.*`, `lm_head.*`), e o `strict=True` recusava essas chaves. Elas agora são descartadas por uma lista explícita (`encoder.PRETRAINING_ONLY_PREFIXES`). Qualquer outra chave inesperada continua sendo erro, e há um teste para isso.
- **Validação do CLIP:** comparação com o modelo oficial do open_clip (`ViT-B-16-quickgelu`) carregado do mesmo arquivo.
- **Medição:** 192 imagens 200×200 de ruído (o tamanho do UTKFace), em lotes de 32, no i5-1335U.

**Prova de que foi feito.**
- **Commits:** `6ce0cf0` (hashes e correção do FaRL) e `0b4c6da` (medição com o perfil `balanced`).
- **Integridade:** os três pesos carregam e conferem com os hashes registrados. Um arquivo diferente agora faz o carregamento falhar.
- **CLIP:** cosseno mínimo de 1,0 entre o nosso encoder e o open_clip oficial. FaRL e CLIP dão embeddings diferentes (cosseno médio de 0,03).
- **Velocidade (imagens/s):**

  | Perfil de energia | Threads | FaRL | CLIP |
  |---|---|---|---|
  | `power-saver` | 4 / 8 | 1,4 / 2,1 | — |
  | `balanced` | 4 / 8 / 10 | 3,7 / 6,0 / 6,5 | 4,1 / 6,7 / 7,2 |

  Com o `balanced` e 8–10 threads, são ~1 h por backbone para ~21,5 mil imagens. Pico de RAM: ~1,4 GB com o FaRL carregado e ~1,7 GB com os dois carregados em sequência.
- **Não provado:**
  - as licenças dos três modelos;
  - o YuNet em rostos reais (só foi verificado que inicializa);
  - a velocidade com o UTKFace real;
  - a extração completa.

**Relação com o artigo.**
- Confirma que o checkpoint é o do paper (`FaRL-Base-Patch16-LAIONFace20M-ep16`, citado no README do código dos autores).
- O paper usa só o encoder de imagem congelado (§4.1), então descartar a cabeça de pré-treino não muda o método.

---

## Spec 003 — Modelagem clássica

**Resumo.** São os modelos clássicos exigidos pela disciplina, sobre os mesmos embeddings FaRL do MLP do paper:
- baseline linear e mais 5 famílias do scikit-learn (KNN, árvore, floresta, AdaBoost e MLP);
- duas tarefas: idade (regressão) e menor de 18 (classificação);
- holdout, k-fold, Leave-One-Person-Out no FG-NET e otimização com Optuna (TPE) e Grid Search no KNN;
- experimentos `01-baseline`, `02-comparacao-modelos` e `03-otimizacao-hiperparametros` no MLflow, com uma tabela comparativa.

Inclui o carregador dos embeddings reais do banco, que também cumpre a T11 da spec 004.

**Como foi feito.**
- **Especificação:** [spec](../specs/003-modelagem-classica/spec.md), [plan](../specs/003-modelagem-classica/plan.md) e [tasks](../specs/003-modelagem-classica/tasks.md). Os hiperparâmetros padrão, os espaços de busca, a grade do KNN e a regra de seleção (os 2 melhores não lineares de cada tarefa, com desempate pela métrica de apoio) foram fixados antes de qualquer resultado.
- **Código:**
  - [src/limiar/classic/](../src/limiar/classic/): `models`, `validation`, `selection`, `search`, `run` e `report`;
  - [src/limiar/data/embeddings.py](../src/limiar/data/embeddings.py).
- **Sem vazamento (Art. 5):**
  - scaler e PCA ficam dentro do `Pipeline` e são reajustados em cada fold;
  - na `menor18`, o limiar com recall 0,99 vem do `val` (no k-fold e no holdout) ou de pessoas de calibração (no LOPO), nunca do conjunto avaliado, e cada protocolo confere essa disjunção;
  - no LOPO, cada uma das pessoas é avaliada exatamente uma vez, e nunca está no treino da própria rodada.
- **Dois problemas encontrados e corrigidos:**
  - o PCA pedia mais componentes do que o treino do LOPO tinha de amostras, e agora usa um `ClampedPCA`;
  - o OpenBLAS com 12 threads deixava um PCA pequeno ~15 vezes mais lento (285 ms contra 16 ms), e agora o treino roda com 4 threads de BLAS.

**Prova de que foi feito.**
- **Commit:** `0b4c6da`.
- **Testes:** 43 novos (38 unitários, 4 com Postgres descartável e 1 de integração). Suíte completa: 147 passando em ~2,5 min.
- **Critérios de aceite:** CA1 a CA7.
  - CA2: a média aprendida pelo scaler de cada fold é a média dos 4 folds de treino.
  - CA3: o limiar de calibração sempre vem do `val`.
  - CA4: nenhuma pessoa aparece em treino e teste da mesma rodada do LOPO.
  - CA5: a mesma seed dá o mesmo resultado no Optuna e no Grid Search.
  - CA6: a regra de seleção aplica o desempate certo.
  - CA7: o carregador recusa duas versões de pesos e invalida o cache quando o banco muda.
- **Rodada de demonstração** com dados sintéticos (1.200 amostras, 20 pessoas no FG-NET sintético, 3 tentativas do Optuna): 01 → 02 → seleção → 03 → avaliação final → tabela, em ~4 min. Os números são sintéticos e não têm valor científico.
- **Para reproduzir:** `.venv/bin/pytest tests/unit/test_classic_*.py` e `python -m limiar.classic.run --experiment todos --synthetic`.
- **Não provado:** o CA8 (rodar com os embeddings reais), que depende dos datasets em `data/raw/` e da extração da spec 002.

**Relação com o artigo.**
- O paper não avalia modelos clássicos. Esta spec dá uma referência sem aprendizado profundo sobre o **mesmo** embedding FaRL congelado (§4.1).
- A tarefa `menor18` é a cabeça T = 18 isolada, sem multitarefa.
- Segue o protocolo de decisão do paper: ponto de operação com **recall 0,99** e métrica **F2** (§5.3.2). Diverge num ponto: o limiar é escolhido na validação, enquanto o paper o escolhe no próprio teste ([ADR 0006](adr/0006-ponto-operacao-recall-99.md)).
- O LOPO no FG-NET (protocolo B, [ADR 0008](adr/0008-papel-do-fgnet.md)) é o Leave-One-Out exigido pela disciplina. O paper usa o FG-NET só como parte do ASORES-39k.

---

## Spec 006 — Ingestão (MQTT → Postgres)

**Resumo.** É o serviço que recebe dos totens, pelo MQTT, os embeddings e os status. Ele valida cada mensagem contra o contrato v1 e grava em `raw.*`. Mensagens fora do contrato vão para `raw.rejected_message`, com o motivo. Com isso, o caminho em tempo real só recebe dados que seguem o contrato e nenhuma imagem (Art. 2 e 3).

**Como foi feito.**
- **Especificação:** [spec](../specs/006-ingestao/spec.md), [plan](../specs/006-ingestao/plan.md) e [tasks](../specs/006-ingestao/tasks.md).
- **Código** em [src/limiar/ingestor/](../src/limiar/ingestor/):
  - `validation.py`: validação pura, sem MQTT nem banco;
  - `store.py`: gravação;
  - `service.py`: o cliente MQTT.
- **Regras do contrato, na ordem:**
  1. formato do tópico (que escolhe o schema);
  2. parse sem `NaN`/`±Infinity`;
  3. JSON Schema com `format_checker` e `rfc3339-validator`, para validar `uuid` e `date-time`;
  4. `device_id` do tópico igual ao do payload;
  5. tamanho e norma do embedding.
- **O contrato é a fonte da verdade:** a primeira versão rejeitava `NaN` com o motivo `json`. O README do contrato MQTT manda usar `schema`, e um teste pegou a divergência. O código foi corrigido para seguir o contrato.
- **Sem duplicar nada:**
  - um evento repetido é descartado pelo `event_id`;
  - um status retained reentregue não duplica, pela restrição de unicidade do banco;
  - `last_status_at` usa o `received_at`, porque o `sent_at` da Last Will é o horário da conexão, não o da queda.
- **Sem perder nada:** MQTT 5, sessão persistente e ack manual dado só depois do commit. Se o banco falhar, o processo sai sem dar ack, o compose o reinicia e o broker reentrega (*crash-only*).
- **Imagem própria sem PyTorch,** com um `.dockerignore` em lista de permissões: o contexto de build é a raiz do repositório, que tem mais de 1 GB em `data/` e o `.venv`.

**Prova de que foi feito.**
- **Commit:** `af3ff98`.
- **Testes:** 18 novos, todos passando.
  - 12 de validação: os exemplos do contrato e os 6 motivos de rejeição, inclusive data inválida, UUID inválido, `NaN`, `-Infinity` e campo de imagem.
  - 3 de gravação no Postgres descartável.
  - 2 de ponta a ponta com um Mosquitto descartável (a mesma imagem do compose) e Postgres:
    - um evento publicado com o ingestor parado chega quando ele volta;
    - derrubando a conexão do banco, o ingestor sai sem dar ack e a mensagem chega na volta.
  - 1 da fixture do contrato no banco.
- **No compose (CA6 e CA7):**
  - `docker compose up -d --wait ingestor` deixou o serviço `healthy`;
  - o exemplo válido publicado com `mosquitto_pub` apareceu em `raw.embedding_event` (a linha de teste foi apagada depois);
  - a imagem não tem `torch`, tem 211 MB e o ingestor usa ~28 MiB dos 256 MiB.
- **Não provado:**
  - a carga com vários totens publicando ao mesmo tempo, que depende do simulador de totens (spec 005);
  - o limite de 1.000 mensagens na fila do Mosquitto por sessão desconectada, que está documentado mas não foi testado.

**Relação com o artigo.** O paper não tem um sistema em tempo real. Esta spec é da parte de MLOps do projeto, a privacidade desde o projeto ([ADR 0002](adr/0002-edge-publica-embeddings.md)), e o ingestor garante que só embeddings, nunca imagens, chegam ao banco. Os eventos gravados aqui são o que o modelo multitarefa do paper vai classificar na inferência em lote (spec 007).
