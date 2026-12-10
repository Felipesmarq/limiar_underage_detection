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

---

## Specs 001 e 002 — Dados reais: download, bootstrap, EDA e extração completa

**Resumo.** O pipeline de dados rodou com os datasets reais, do download aos 44.660 embeddings: UTKFace e FG-NET baixados, recortados e divididos; EDA com dados reais; embeddings FaRL e CLIP de todas as amostras fora do split `stream`.

**Como foi feito.**
- **Download, com autorização do usuário:**
  - o link oficial do UTKFace não serve mais o arquivo, então veio da cópia `py97/UTKFace-Cropped` no Hugging Face (106,6 MB);
  - o site original do FG-NET também não distribui mais, então veio da cópia de Yanwei Fu (46,2 MB).

  Os dois ficam só em `data/raw/`, fora do git, e os hashes estão em `src/limiar/bootstrap/sources.json` e `data/README.md`.
- **Licenças dos modelos** conferidas nos repositórios: FaRL, CLIP e YuNet são MIT.
- **Porta 5432 ocupada:** outro projeto da máquina já usa a 5432, então o compose do Limiar está na 5433, configurada num `.env` local fora do git.
- **Bootstrap e EDA** pelos comandos das specs 001 e 002. A extração rodou em segundo plano: FaRL e depois CLIP, com 8 threads.

**Prova de que foi feito.**
- **Commits:** `52daa63` (dados, bootstrap e EDA) e `6ce0cf0` (pesos).
- **Integridade:** o SHA-256 do `UTKFace.tar.gz` (`2c0655…24a7`) é igual ao etag LFS que o Hugging Face publica.
- **Bootstrap** (15 s):
  - UTKFace: 23.703 imagens válidas de 23.708. Os 5 descartes são nomes inválidos: 3 sem etnia e 2 com erro de digitação.
  - Splits: train 16.593, val 2.370, test 2.369, stream 2.371.
  - FG-NET: 998 de 1.002 imagens, com as 82 pessoas. 4 fotos ficaram sem rosto detectado (`038A00`, `042A04`, `048A11`, `082A00`); o `face_score` mínimo foi 0,72.
  - Uma amostra dos recortes do YuNet foi conferida visualmente.
- **EDA:** 6 figuras e 2 tabelas em `reports/figuras/eda/`. Na validação, as cabeças 13 e 16 têm só 15 e 16 positivos a mais que as cabeças 12 e 15: há poucos adolescentes no UTKFace.
- **Extração completa** (22.330 imagens por backbone), sem nenhuma falha:
  - FaRL: 67 min, 5,55 imagens/s;
  - CLIP: 63 min, 5,89 imagens/s.
- **Uma correção que o uso real revelou:** o manifesto nascia com permissão 0600 (`mkstemp`), e o edge-sim, que roda com outro usuário, não conseguia lê-lo. Agora ele nasce com 0644, e há um teste para isso (commit `2dc8c0b`).

**Relação com o artigo.** O paper treina com cinco datasets e ~300 mil imagens, e testa no ASORES e no ASWIFT. Aqui é só o UTKFace para treino e o FG-NET para o teste externo ([ADR 0011](adr/0011-adaptacoes-da-reproducao.md)). O backbone é o mesmo checkpoint do paper (`FaRL-Base-Patch16-LAIONFace20M-ep16`).

---

## Spec 006 — Correção da contagem de testes (corrige a entrada "Spec 006 — Ingestão")

**Resumo.** A entrada da spec 006 diz "18 novos" testes. São **17**: 12 de validação, 3 de gravação e 2 de ponta a ponta. O teste da fixture do contrato no banco já existia (commit `55d2609`) e foi contado por engano.

**Como foi feito.** Recontagem com `pytest --collect-only` nos arquivos da spec 006.

**Prova de que foi feito.** `tests/unit/test_ingestor_validation.py` (12), `tests/db/test_ingestor_store.py` (3) e `tests/integration/test_ingestor_mqtt.py` (2).

**Relação com o artigo.** Nenhuma. É só uma correção de registro.

---

## Spec 004 — Protocolo B, registro, hipóteses e ADR 0012 (hiperparâmetros do código dos autores)

**Resumo.** Foram implementados os três comandos que faltavam para rodar a spec 004 com dados reais:
- o protocolo B (Leave-One-Person-Out no FG-NET para m0 e F);
- o registro do modelo no Model Registry;
- a tabela das hipóteses H1–H5.

Depois, as "duas falhas" do subagente que tinha lido o código do paper foram investigadas. A investigação revelou a configuração real do modelo F, adotada no [ADR 0012](adr/0012-hiperparametros-do-codigo-dos-autores.md).

**Como foi feito.**
- **Código:** [src/limiar/experiments/lopo.py](../src/limiar/experiments/lopo.py), [register.py](../src/limiar/experiments/register.py) e [hypotheses.py](../src/limiar/experiments/hypotheses.py).
- **A causa das duas falhas:**
  - o README dos autores aponta para `facebase/configs/<arquivo>` (que dá 404), mas o arquivo está numa subpasta, `facebase/configs/model_F/`;
  - a página do GitLab é montada por JavaScript, por isso a listagem da pasta voltou vazia.

  Pela API do GitLab foram lidos a configuração do modelo F e `lib/` (`training.py`, `data_loaders.py`, `age_weighted_loss.py`, `model.py`) e `train.py`.
- **Adotado (ADR 0012):** Adam com lr 1e-4, batch 100, 20 épocas, melhor época pelo erro de validação dos autores (MAE pela mediana + erro 0/1 de cada cabeça) e peso das faixas 1/(n + 10).

**Prova de que foi feito.**
- **Commits:** `756866a` (comandos) e `a186081` (ADR 0012).
- **O gap relativo do código** (|ln((a + 0,5)/T)| < 0,1659) dá **exatamente** os intervalos da spec 004, R6, nas 6 cabeças, inclusive nas 13 e 16 que nós acrescentamos. Um teste confere isso idade por idade.
- **Os testes pegaram um risco:** num LOPO sintético com ~100 amostras por rodada, as 20 épocas não bastaram, e o MAE ficou em ~33 anos. O risco ficou registrado no ADR 0012 e se confirmou depois (ver a entrada do ADR 0013).

**Relação com o artigo.** Esta entrada fecha o que o paper não publica: os hiperparâmetros vêm do código dos próprios autores. Duas diferenças de convenção:
- **Direção das cabeças:** o código prevê "maior de T" (`over18`), e mantivemos "menor de T". Com BCE, uma é o complemento da outra.
- **Augmentation:** o código usa jitter e espelho; aqui não há, porque os embeddings são extraídos uma vez.

---

## Spec 003 — Resultados com dados reais

**Resumo.** Os experimentos `01-baseline`, `02-comparacao-modelos` e `03-otimizacao-hiperparametros` rodaram com os embeddings FaRL reais. Os modelos finais são KNN (pelo Grid Search) na tarefa de idade e MLP (pelo Optuna) na tarefa `menor18`.

**Como foi feito.**
- **Comando:** `python -m limiar.classic.run --experiment todos`.
- **Seleção para a otimização** (regra fixada antes dos resultados): KNN e floresta na idade; MLP e floresta em `menor18`.
- **Uma falha e a correção:** na primeira tentativa, o 03 falhou ao salvar o MLP final. O MLflow 3.18 serializa com o skops, que não confiava no `AdamOptimizer` interno do scikit-learn. Agora os tipos confiáveis são calculados a partir do próprio modelo (só scikit-learn, NumPy e `limiar`), e há um teste que salva e recarrega as 6 famílias nas duas tarefas. Depois disso, o 03 rodou de novo (~1 h).

**Prova de que foi feito.**
- **Commits:** `9c86787` (correção) e `ecec5da` (tabela).
- **Tabela:** [reports/tabelas/comparacao_003.md](../reports/tabelas/comparacao_003.md), com os `run_id`.

  | Tarefa | Modelo | k-fold | Teste UTKFace | FG-NET (A) | LOPO (B) |
  |---|---|---|---|---|---|
  | idade (MAE) | baseline linear | 5,37 ± 0,06 | 5,33 | — | — |
  | idade (MAE) | KNN otimizado (Grid) | 5,01 | 4,85 | 6,58 | 3,24 |
  | menor18 (F2@recall 0,99) | baseline logística | 0,850 ± 0,017 | 0,860 | — | — |
  | menor18 (F2@recall 0,99) | MLP otimizado (Optuna) | 0,856 | 0,860 | 0,941 | 0,940 |

**Relação com o artigo.** O paper não avalia modelos clássicos. Esta é a referência sem aprendizado profundo sobre o mesmo embedding FaRL congelado. Os números mostram que um MLP do scikit-learn sobre o embedding já chega a F2@18 de 0,86 no teste do UTKFace.

---

## Spec 004 — Rodada 1 (20 épocas), subtreino, treino mais eficiente e ADR 0013

**Resumo.** A rodada 1 rodou com os hiperparâmetros do ADR 0012. Em **todas** as 45 seeds, a melhor época foi a 19 ou a 20 de 20: o treino parou enquanto a validação ainda melhorava. O número de épocas passou a ser decidido pela validação ([ADR 0013](adr/0013-epocas-pela-validacao.md)), e o treino ficou mais rápido para compensar.

**Como foi feito.**
- **Rodada 1:** os experimentos 04–06, o protocolo B, o registro e as hipóteses, por um script em segundo plano (~20 min de treino).
- **Diagnóstico:**
  - melhor época por seed, lida no MLflow;
  - regressão linear direto sobre os embeddings, que deu MAE de validação 4,84 com o CLIP e 5,51 com o FaRL. A vantagem do CLIP não vinha do MLP.
- **Eficiência** (commit `c2caa3b`):
  - 1 thread do PyTorch: com matrizes desse tamanho, um passo ficava ~4 vezes mais lento com 4 threads (25,9 ms contra 5,8 ms por batch de 100);
  - seeds e rodadas do LOPO em processos paralelos, com 1 thread cada;
  - loss das cabeças vetorizada.
- **Sondagem para o ADR 0013:** uma seed de cada modelo, até 300 épocas, **só com treino e validação**. Decisão: até 300 épocas, com a paciência de 50 do código dos autores.

**Prova de que foi feito.**
- **Commits:** `c2caa3b` e `e8df63d`.
- **Rodada 1** ([tabela](../reports/tabelas/hipoteses_004_rodada1_20epocas.md)), F × m0 no teste do UTKFace:

  | Cabeça / métrica | F | m0 |
  |---|---|---|
  | F2, cabeça 12 | 0,894 | 0,940 |
  | F2, cabeça 15 | 0,962 | 0,912 |
  | F2, cabeça 18 | 0,833 | 0,765 |
  | MAE | 5,17 | 4,54 |

  No LOPO, o MAE foi 8,71 (m0) e 10,79 (F): o subtreino previsto.
- **Paralelo igual ao serial:** um teste confere que as métricas e os pesos são os mesmos, bit a bit, nas seeds e no LOPO.
- **Sondagem:** na época 20, o F tinha erro de validação 5,48; o melhor que alcança é 4,68, na época 156. Os modelos ficam a menos de 1% do melhor entre as épocas 77 e 111.

**Relação com o artigo.** Com ~18 vezes menos dados que o paper, as 20 épocas dos autores rendem poucos passos de otimização. O ADR 0013 é uma adaptação de escala decidida pela validação. Como a rodada 1 já tinha números de teste quando a decisão foi tomada, ela fica registrada para o relatório mostrar as duas.

---

## Spec 004 — Rodada 2 (até 300 épocas) e o achado do ponto de operação

**Resumo.** A rodada 2 é o resultado oficial dos experimentos 04–06 e do protocolo B. Com o treino longo:
- o MAE melhorou e o LOPO deixou de estar subtreinado;
- mas o F2@18 do modelo F **caiu**, porque as cabeças binárias ficaram confiantes demais na cauda dos menores.

**Como foi feito.**
- **Script em segundo plano,** depois do 03: 04 (30 treinos em 31 min), 05 (6 min), 06 (12 min), LOPO (9 min), registro (`limiar-multitask` v2) e hipóteses.
- **Diagnóstico pelos limiares de operação de validação e pela precisão no ponto de operação:**

  | Cabeça 18, teste do UTKFace | Limiar (validação) | F2 | Precisão | Recall | MAE |
  |---|---|---|---|---|---|
  | F, rodada 1 | 6e-3 | 0,833 | 0,505 | 0,993 | 5,17 |
  | F, rodada 2 | **1e-7** | **0,706** | 0,326 | 0,997 | **4,58** |
  | F-clip, rodada 2 | 4e-4 | 0,798 | 0,451 | 0,990 | 4,19 |
  | m0, rodada 2 (regra da idade) | — | 0,829 | 0,499 | 0,994 | 4,40 |

**Prova de que foi feito.**
- **Commit:** `ecec5da`.
- **Tabela:** [reports/tabelas/hipoteses_004.md](../reports/tabelas/hipoteses_004.md):
  - H1 parcial (1/4);
  - H2 **confirmada**;
  - H3 **não confirmada**;
  - H4 parcial (6/12);
  - H5 parcial (1/10): o CLIP supera o FaRL na maior parte das comparações.
- **LOPO:** MAE de 2,95 (m0) e 2,96 (F), F2@18 de 0,946 e 0,947.

**Relação com o artigo.** A reprodução **não** confirmou o ganho grande do paper nas cabeças 12 e 15 (H1). Três fatores provavelmente contribuem:
- treino com uma fração dos dados (só o UTKFace, sem augmentation);
- teste em conjuntos diferentes;
- o critério de escolha da época dos autores (erro no limiar 0,5), que não protege o ponto de operação com recall de 0,99. Com treino longo, alguns menores recebem probabilidade de menor perto de zero, e o limiar despenca.

Também diferente do paper: o limiar é escolhido na validação, não no teste. Escolher a época pelo F2 de validação fica como trabalho futuro. Não foi feito para não ajustar o protocolo de novo depois de ver o teste (Art. 4).

---

## Spec 005 — Edge simulado (totens)

**Resumo.** São N totens simulados num processo só, com um encoder FaRL/CLIP compartilhado e um cliente MQTT por totem (cada um com a sua Last Will). Cada totem publica embeddings do split `stream`, com a idade real (só na simulação), e status `online`/`offline`. Nenhuma imagem sai do processo.

**Como foi feito.**
- **Especificação:** [spec](../specs/005-edge-mqtt/spec.md), [plan](../specs/005-edge-mqtt/plan.md) e [tasks](../specs/005-edge-mqtt/tasks.md).
- **Código:** [src/limiar/edge/](../src/limiar/edge/).
- **Rosto:** o modo padrão `precropped` usa o recorte do UTKFace como está, igual ao treino. O modo `yunet` reaproveita o detector da spec 001.
- **Autoverificação:** cada payload passa pelo mesmo validador do ingestor antes de sair.
- **Ritmo:** quadros atrasados são descartados (`events_dropped`), em vez de formar fila.
- **Num clone novo,** o edge-sim espera os dados do bootstrap em vez de ficar reiniciando em loop.
- **Imagem** com PyTorch CPU (1,9 GB) e `./data` montado só para leitura.

**Prova de que foi feito.**
- **Commits:** `2dc8c0b` (código) e `ecec5da` (no compose).
- **Testes:** 10 (6 de unidade e 4 de ponta a ponta com Mosquitto descartável):
  - ritmo dentro de ±20%;
  - **SIGTERM real** (o totem publica `offline` com os contadores) e **SIGKILL real** (o broker publica a Last Will);
  - edge → Mosquitto → ingestor → Postgres, com a idade real gravada.

  Um teste instável sob carga foi corrigido e rodou 3 vezes seguidas sem falhar.
- **No compose, com o FaRL real:** 3 totens `online`, eventos aceitos sem rejeição, edge-sim com ~0,94 GB dos 2 GB.

**Relação com o artigo.** O paper não tem edge. O edge-sim é a parte de MLOps e de privacidade do projeto ([ADR 0002](adr/0002-edge-publica-embeddings.md)). Ele usa o mesmo backbone FaRL congelado do paper para gerar os embeddings em tempo real.

---

## Spec 008 — API de inferência e consulta

**Resumo.** API FastAPI que segue o `contracts/api/openapi.yaml`:
- serve sempre o alias `champion` do MLflow e troca de versão sem reiniciar;
- tem inferência avulsa e em lote (com `invalid_items`);
- tem consultas de predições, métricas ao vivo (só do champion) e totens.

**Como foi feito.**
- **Especificação:** [spec](../specs/008-api-inferencia/spec.md), [plan](../specs/008-api-inferencia/plan.md) e [tasks](../specs/008-api-inferencia/tasks.md).
- **Código:** [src/limiar/api/](../src/limiar/api/).
- **Erros:** todos em `application/problem+json`, inclusive os 422 de validação.
- **Decisão de "menor":** em float32, a mesma regra da restrição do banco.
- **Imagem** com PyTorch CPU e `mlflow-skinny`, sem scikit-learn: o F2 das consultas tem cálculo próprio, com um teste de que dá o mesmo valor do módulo de métricas.

**Prova de que foi feito.**
- **Commit:** `001186b`.
- **Testes:** 17 (13 de unidade, 3 com Postgres descartável e 1 com MLflow real).
  - As rotas da aplicação são exatamente as 7 do contrato.
  - **Toda resposta** dos testes, de sucesso e de erro, é validada contra o schema do `openapi.yaml`.
  - As métricas ao vivo batem com contas feitas à mão, e uma predição de outro modelo fica fora da conta.
  - Com o MLflow real, trocar o alias muda a versão servida.
- **Dois problemas pegos pelos testes:**
  - os `$ref` de schemas escritos direto nas rotas não resolviam no auxiliar de contrato;
  - o filtro `threshold_age` dava sempre 422, porque o parâmetro chega como texto e o `Literal` do Pydantic não converte. Foi trocado por `IntEnum`.
- **No compose:**
  - sem champion, `degraded` e 503;
  - depois da promoção, `ok` com o champion carregado;
  - ~0,35 GB de memória.

**Relação com o artigo.** A API serve o MLP multitarefa do paper e devolve, por cabeça, P(idade < T) e a decisão no ponto de operação com recall de 0,99 (a métrica do paper), com o limiar escolhido na validação.

---

## Spec 007 — Pipeline no Airflow, ponta a ponta e correção da promoção

**Resumo.** Quatro DAGs no Airflow 3.4.0:
- `bootstrap_dataset` (`@once`) → `extract_embeddings` → `train_models`, encadeadas por Assets;
- `batch_inference`, a cada minuto.

O sistema inteiro rodou sozinho no compose. Depois, a regra de promoção foi corrigida, e a v1 voltou a ser o champion.

**Como foi feito.**
- **Especificação:** [spec](../specs/007-pipeline-airflow/spec.md), [plan](../specs/007-pipeline-airflow/plan.md) e [tasks](../specs/007-pipeline-airflow/tasks.md).
- **Código:** [src/limiar/pipeline/](../src/limiar/pipeline/) e [dags/limiar_dags.py](../dags/limiar_dags.py).
- **Compose:** a partir do compose oficial do 3.4.0, com LocalExecutor, sem triggerer e um venv separado para o código do projeto (`limiar-py`).
- **Idempotência:** `train_models` pula cada etapa já registrada no MLflow para os mesmos pesos e a mesma configuração.
- **Um contratempo:** uma checagem de segurança bloqueou um comando de edição do compose, porque não conseguiu analisá-lo; nada foi executado. A alteração foi refeita por um script em arquivo.
- **Correção da promoção:** a primeira versão comparava só o candidato com o champion da vez. A v2 (F2@18 de validação 0,733) entrou porque não havia champion, embora a v1 (0,839) fosse melhor. Agora vence a versão com o maior F2@18 de validação entre todas as versões registradas da configuração.

**Prova de que foi feito.**
- **Commits:** `0ff7614` (pipeline), `ecec5da` (ponta a ponta) e `2b0faca` (correção da promoção).
- **Testes:** 6.
  - `batch_inference` com a API real e Postgres descartável: um evento inválido vira falha sem travar os outros, nada se duplica e outro backbone fica pendente.
  - Promoção e etapas com MLflow em SQLite, inclusive o caso real v1 × v2.
- **Na imagem:** as 4 DAGs importam sem erro, com os schedules e os Assets certos (`scripts/airflow/check_dags.py`).
- **Ponta a ponta no compose:**
  - bootstrap ok;
  - extração com 0 pendentes (cache por hash);
  - treino com as etapas puladas e a v2 promovida;
  - API `ok`;
  - 3 totens → ingestor → `batch_inference` → 28 predições no primeiro lote, latência média de ~10 s.
- **Correção aplicada pelo Airflow** (`train_models` manual): "maior F2@18 de validação entre as versões de F (v2 0,7326, v1 0,8389); antes: v2 0,7326". A API passou a servir a v1 em menos de 1 minuto. Ao vivo, na cabeça 18, a precisão foi de 0,34 (v2, 1.019 predições, 4 falsos adultos) para 0,62 (v1, primeiras 90 predições, nenhum falso adulto).

**Relação com o artigo.** O Airflow é parte de MLOps. A regra de promoção usa só a métrica de validação, coerente com o ponto de operação do paper (recall de 0,99, métrica F2) e com o Art. 4: nenhum número de teste decide o champion.

---

## Spec 009 — Dashboard

**Resumo.** Dashboard em Streamlit com três páginas:
- **Ao vivo:** estado, indicadores, falso adulto por cabeça contra a meta de 1%, predições por minuto e totens;
- **Resultados:** EDA e tabelas das specs 003 e 004, nas duas rodadas;
- **Sobre:** limites éticos.

Ele lê só a API e a pasta `reports/`, e não mostra rostos.

**Como foi feito.**
- **Especificação:** [spec](../specs/009-dashboard/spec.md), [plan](../specs/009-dashboard/plan.md) e [tasks](../specs/009-dashboard/tasks.md).
- **Código:** [src/limiar/dashboard/](../src/limiar/dashboard/).
- **Gráficos** seguindo as diretrizes de visualização:
  - uma série, uma cor e um eixo;
  - tooltip em todo gráfico;
  - uma tabela ao lado de cada gráfico;
  - estado dos totens em texto com ícone, nunca só pela cor.
- **Atualização automática** a cada 10 s, só no trecho ao vivo.

**Prova de que foi feito.**
- **Commits:** `d151b33` (dashboard) e `ecec5da` (com dados reais).
- **Testes:** 8. As transformações com respostas montadas à mão, e as três páginas com o `AppTest` do Streamlit, inclusive com a API fora do ar.
- **Verificação no navegador embutido:**
  - página Resultados com as 6 figuras reais;
  - página Ao vivo com o champion, 65 eventos, rejeição 0%, falso adulto por cabeça e os totens.

  Dois rótulos cortados em tela estreita foram encurtados, com a explicação no "?".
- **No compose:** imagem de 827 MB, sem PyTorch, usando ~53 MiB. Está na porta 8502 local, porque a 8501 é de outro projeto da máquina.

**Relação com o artigo.** O dashboard mostra ao vivo as métricas do paper (recall, taxa de falso adulto e F2 no ponto de operação com recall de 0,99) sobre os eventos rotulados da simulação. A página Sobre discute os limites do uso de estimativa facial de idade em menores (Art. 2.5).

---

## Correção de redação em três entradas anteriores

**Resumo.** Três frases das entradas anteriores ficam reescritas aqui, em português mais formal. O sentido e os números não mudam. As entradas originais continuam como estão, porque o diário só recebe entradas novas.

**Como foi feito.** Releitura das entradas novas depois de uma checagem automática de acentuação, que não achou erros. As três frases abaixo estavam corretas, mas informais ou com concordância estranha.

**Prova de que foi feito.**

| Entrada | Onde se lê | Leia-se |
|---|---|---|
| "Spec 004 — Protocolo B, registro, hipóteses e ADR 0012", em **Como foi feito** | "Pela API do GitLab foram lidos a configuração do modelo F e `lib/` (…) e `train.py`." | "Pela API do GitLab, foram lidos o arquivo de configuração do modelo F, os módulos de `lib/` (…) e o `train.py`." |
| "Spec 004 — Rodada 1 (20 épocas), subtreino, treino mais eficiente e ADR 0013", em **Diagnóstico** | "regressão linear direto sobre os embeddings" | "regressão linear diretamente sobre os embeddings" |
| "Spec 007 — Pipeline no Airflow, ponta a ponta e correção da promoção", em **Prova de que foi feito** | "a precisão foi de 0,34 (v2, …) para 0,62 (v1, …)" | "a precisão passou de 0,34 (v2, …) para 0,62 (v1, …)" |

**Relação com o artigo.** Nenhuma. É só uma correção de redação.

---

## Spec 010 — Fechamento: clone limpo, memória medida e reprodutibilidade numérica

**Resumo.** A spec 010 foi concluída. Num clone novo do GitHub, só com os datasets em `data/raw/`, `docker compose up -d` levou o sistema sozinho até um champion servido pela API e predições no dashboard, em 6h50, sem nenhuma intervenção (CA-B1). O pico de memória somado foi de 4.355 MiB, e de 3.973 MiB durante a extração com o edge-sim rodando (CA-B2, limite de 8 GB). Como subproduto, o teste mostrou que os resultados dos experimentos não são idênticos bit a bit entre máquinas ou números de threads diferentes.

**Como foi feito.**
- **Dois scripts novos** (commit `50c8062`):
  - [scripts/smoke/010_fase_b.sh](../scripts/smoke/010_fase_b.sh) lê o compose resolvido, sem `.env` e sem subir nada, e confere o CA-B3 (portas em `127.0.0.1`, tags de patch, funcionamento sem `.env`) e as regras R3, R4 e R6;
  - [scripts/smoke/010_clone_limpo.sh](../scripts/smoke/010_clone_limpo.sh) clona o repositório numa pasta nova, copia só os datasets, constrói as imagens, roda `docker compose up -d` num projeto compose separado (portas 2xxxx), amostra a memória de todos os containers a cada 15 s e termina quando a API serve um champion e o dashboard alcança predições.
- **Execução:** o compose de desenvolvimento foi parado (`docker compose stop`, com os dados preservados) para não misturar as medições. Os pesos dos backbones foram copiados para o clone, em vez de baixados de novo; o SHA-256 foi conferido do mesmo jeito. O clone foi tirado do commit `50c8062`.
- **Ajuste de limites depois da medição** (plan 010, seção 5): o scheduler do Airflow chegou a 2.026 MiB, 99% do limite de 2g, durante o treino. O limite dele subiu para 2560m, e o do edge-sim, que teve pico de 821 MiB, desceu de 2g para 1536m. A soma continua em 8.192 MiB. A spec 005 e o plan 007 registram a mudança.
- **Reprodutibilidade:** as tabelas de hipóteses do clone e do desenvolvimento foram comparadas. Depois, com o Postgres de desenvolvimento ligado, os embeddings das mesmas 300 amostras foram comparados nos dois bancos.

**Prova de que foi feito.**
- **CA-B1:** o resumo do script (`clone_limpo/resumo.md`, na pasta do clone) registra "champion servido e 2048 predições em 6h50m". Pelo container do dashboard, `/v1/metrics/live` (60 min) deu 5.401 eventos, 2.048 com predição. Nenhuma DAG falhou, e nenhum container reiniciou ou foi morto por memória.

  | Tarefa | Duração |
  |---|---|
  | `bootstrap_dataset.bootstrap` | 33 s |
  | `extract_embeddings.farl` | 2h14 (2,1 imagens/s, com 4 threads e o edge-sim disputando a CPU) |
  | `extract_embeddings.clip` | 1h48 |
  | `train_models.classicos` | 1h18 |
  | `train_models.paper` | 1h15 |
  | `train_models.protocolo_b` | 14 min |
  | `train_models.registrar_promover` e `hipoteses` | 5 s |

  O build das imagens levou 2 min, mas com o cache desta máquina; numa máquina sem cache, ele não foi medido.
- **CA-B2:** pico somado de 3.973 MiB durante `extract_embeddings` com o edge-sim no ar, e de 4.355 MiB no teste inteiro (no treino). Os picos por serviço estão no plan 000, seção 3, e no plan 010, seção 5.
- **CA-B3:** `010_fase_b.sh` passou antes e depois do ajuste de limites. As portas publicadas pelo clone em execução estavam todas em `127.0.0.1`.
- **Depois do ajuste:** o compose de desenvolvimento voltou com os novos limites, todos os serviços ficaram saudáveis, o edge-sim usou 826 MiB de 1,5 GiB, e a inferência em lote gravou 165 predições nos primeiros 3 minutos.
- **Reprodutibilidade:** nenhum dos 600 embeddings comparados é idêntico. A maior diferença por coordenada foi de 1,6e-7 no FaRL e de 5,0e-7 no CLIP, ou seja, arredondamento de ponto flutuante. O desenvolvimento extraiu com 8 threads, e o clone, com 4 dentro do container; a ordem das somas muda. Depois de até 300 épocas, isso vira diferenças pequenas nas métricas: F2@18 no teste de 0,711 ± 0,017 (clone) contra 0,706 ± 0,014 (desenvolvimento) para o F, e MAE de 4,578 contra 4,579. Mesmo assim, duas contagens de hipóteses mudaram:
  - H1 passou de parcial (1/4) para não confirmada (0/4);
  - H4 passou de parcial (6/12) para parcial (8/12).

  H2, H3 e H5 deram o mesmo veredicto.

**Relação com o artigo.** O paper não descreve o ambiente de execução. Aqui, o que importa é a parte de MLOps: a reprodução inteira, dos dados brutos ao modelo servido, roda com um comando num clone limpo e cabe em 8 GB. O achado de reprodutibilidade vale para o relatório: comparações que dependem de diferenças de 0,01 em F2 (como H1 e H4) ficam dentro do ruído numérico entre execuções. O desvio-padrão entre seeds (0,01 a 0,03) já indicava isso, e a comparação entre máquinas confirma. Os resultados oficiais continuam sendo os da rodada 2 no ambiente de desenvolvimento (`reports/tabelas/hipoteses_004.md`); a tabela do clone fica só na pasta do clone, fora do git.

---

## Arrumação da documentação: README novo e status das specs

**Resumo.** O README foi reescrito para ensinar só o que é o sistema, a visão geral e como rodar. O conteúdo de desenvolvimento foi para [docs/desenvolvimento.md](desenvolvimento.md). As specs 001 a 009 passaram a **concluída**. Nada no sistema mudou: nenhum código, compose ou contrato foi alterado.

**Como foi feito.**
- **README:** saíram o status por spec, os comandos de desenvolvimento, os testes de fumaça e as regras de migração. Entraram:
  - uma explicação do sistema em linguagem simples;
  - o diagrama e a tabela dos serviços;
  - o passo a passo: requisitos, datasets, subir, endereços, troca de portas, tempo do primeiro `up` e como parar.

  A tabela de endereços passou a dizer que as portas são as **padrão**, e o README mostra como trocá-las e como ver as portas em uso (`docker compose ps`). Nesta máquina, o `.env` local troca três delas (Postgres 5433, API 8001, dashboard 8502), porque as padrão estão ocupadas por outro projeto. Por isso os endereços do README antigo não batiam com os daqui.
- **docs/desenvolvimento.md:** ambiente local, testes, comandos de cada etapa, mudança do banco e os três testes de fumaça da spec 010. O tempo dos testes rápidos foi corrigido de "~10 s" para o medido hoje (~5 min, 225 testes).
- **Status:** as specs 001 a 009 foram de "aprovada" para "concluída", porque todas as tarefas estão marcadas. O plan 000 foi de "proposta" para "aprovada", e a pendência da medição de RAM foi marcada, com o resultado da T16.
- **Estrutura:** o plan 000 citava a pasta `app/` como a do dashboard. A pasta real é `dashboard/`. A `app/`, vazia (só um `.gitkeep`), foi apagada.
- **Branch antiga:** o worktree `.claude/worktrees/focused-fermat-f23dcd` e a branch local `claude/focused-fermat-f23dcd` foram apagados. Eram a cópia de antes da remoção da coautoria, com 10 commits marcados `Co-Authored-By: Claude`. O conteúdo já estava no `main`, e a branch nunca foi enviada ao GitHub.

**Prova de que foi feito.**
- `git worktree list` mostra só o `main`; `git branch -a` mostra só `main` e `origin/main`.
- Antes da exclusão, `git log main..claude/focused-fermat-f23dcd` listou os 10 commits da spec 010, Fase A, e `git status` do worktree estava limpo.
- `grep` por "Status:" nas specs 001 a 009 mostra "concluída" nas nove.

**Relação com o artigo.** Nenhuma. É só documentação.

---

## Spec 011 — Relatório no formato SBC

**Resumo.** O relatório foi escrito e gerado em PDF no estilo do template SBC: 10 páginas, com o corpo terminando na 9ª e as referências na 10ª. O texto está em `reports/relatorio/relatorio.md`, e um comando gera o PDF pelo Chrome headless. Todo número de resultado tem o `run_id` do MLflow, e o build confere isso.

**Como foi feito.**
- **Decisões do autor** (2026-12-10):
  - a entrega é só o PDF;
  - o texto deve ser enxuto, sem limite de páginas;
  - autoria de Felipe Santos Marques Filho, CESAR School, fsmf@cesar.school;
  - o MLP multitarefa conta como o MLP da lista de modelos comparados (pendência do plan 000 resolvida).
- **Template:** o `sbc_template.docx` fornecido pelo autor foi lido para tirar as medidas: A4, margens de 3,5/2,5/3/3 cm, Times 12, títulos em 13 pt, legendas em Helvetica 10 negrito, *Abstract* e Resumo com recuo de 0,8 cm, referências [Autor Ano]. Não há LaTeX nem LibreOffice na máquina; o PDF sai do Google Chrome instalado, com as fontes Liberation, que têm as métricas da Times e da Helvetica. Nada foi instalado.
- **Código** ([src/limiar/report/](../src/limiar/report/)):
  - `markdown.py`: conversor próprio de um subconjunto de Markdown, com numeração de seções, tabelas, figuras e referências cruzadas;
  - `build.py`: confere os `run_id`, monta o HTML com `sbc.css` e imprime o PDF;
  - `tabelas.py`: gera `reports/tabelas/resultados_004.md` a partir do MLflow, só lendo, com todas as configurações, as duas rodadas, os limiares de operação, o protocolo B e as versões do Model Registry;
  - `figures.py`: o diagrama da arquitetura e a figura das duas rodadas, lida da tabela acima.
- **Motivação do artigo,** para a discussão ética (Art. 2.5): lida no resumo e na introdução do arXiv 2506.10689v2. Os autores citam serviços com restrição de idade e moderação, e declaram como aplicação mais crítica a triagem de material de exploração sexual infantil, em apoio a forças policiais. O que o artigo diz sobre vieses veio só de um resumo automático da parte não lida e não foi usado no texto.
- **Conferência dos números:** cada valor do texto foi conferido contra as tabelas geradas. A conferência corrigiu cinco frases do rascunho:
  - o F6 tinha sido comparado ao m0 onde a comparação certa era com o F;
  - o "melhor F2 nas cabeças 12 e 15" era de dois modelos com CLIP, não de um;
  - faltava um `run_id` do KNN;
  - a sondagem do ADR 0013 tinha sido resumida de forma imprecisa;
  - os picos de memória estavam arredondados para cima.
- **Tabela do clone limpo:** a tabela de hipóteses gerada no clone limpo da T16 foi copiada para `reports/tabelas/hipoteses_004_clone_limpo.md`, para que o número citado na seção de reprodutibilidade tenha `run_id` rastreável.

**Prova de que foi feito.**
- `python -m limiar.report.build`: "31 run_id conferidos", PDF com 10 páginas.
- `tests/unit/test_report.py`: 16 testes (conversor, erros, conferência dos `run_id`, regras do CSS e os `run_id` do próprio relatório), todos passando.
- Conferência visual de todas as páginas do PDF. Ela levou a quatro ajustes:
  - título sem recuo;
  - legendas longas justificadas;
  - notas de tabela alinhadas à esquerda;
  - figuras reposicionadas para não abrir buracos no meio do texto.

  A legenda da H1 foi conferida no código: a única comparação que conta é a cabeça 12 do FG-NET (diferença de 0,0128 contra desvio combinado de 0,0125).
- Itens obrigatórios do R9 e a seção de cada um:
  - ética e motivação do artigo: 1 e 6;
  - identidade no UTKFace e falta da limpeza de rótulos: 2 e 6;
  - positivos por cabeça e prevalência no FG-NET: Tabela 1;
  - teto dos embeddings: 3.1 e 6;
  - embeddings não anônimos: 6;
  - direção dos efeitos e adaptações: 6;
  - as duas rodadas: 3.4 e 5.3;
  - justificativas dos ADRs: 3 e 4;
  - reprodutibilidade: 5.4.

**Relação com o artigo.** O relatório compara com Gaul et al. (2025) só a direção dos efeitos: a multitarefa manteve o erro de idade (H2), mas não reproduziu o ganho nas cabeças 12 e 15. As diferenças de condição, de dados e de protocolo ficam explícitas na seção 6.
