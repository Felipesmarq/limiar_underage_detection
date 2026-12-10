# 001 — Bootstrap do dataset e EDA

Status: **concluída** · Depende de: constituição (Art. 2, 4, 5, 7), ADRs 0005, 0007, 0008, contracts/db/01_schema.sql · Consumida por: 002 (embeddings), 003/004 (modelos), 005 (edge-sim, split `stream`)

## 1. Por quê

Todo número do projeto depende de **quais imagens** entram em **qual split**. Isso precisa ser decidido uma vez só, de forma determinística, sem vazamento (Art. 5), e registrado no banco e num manifesto. A EDA vale 15% da nota (plano 000) e é obrigatória antes da modelagem, porque mostra para o relatório o desbalanceamento das faixas etárias que motiva o paper.

## 2. Histórias

- **H1 — Pipeline.** A DAG `bootstrap_dataset` (spec 007) roda um comando que lê os arquivos de `data/raw/`, prepara as imagens e grava `ml.bootstrap_sample`, sem intervenção (ADR 0007).
- **H2 — Avaliador.** Se faltar um arquivo ou o hash não bater, eu recebo uma mensagem que diz qual arquivo, onde colocá-lo e de onde baixar.
- **H3 — Extração de embeddings (002).** Cada amostra tem um `file_path` que aponta para uma imagem com o rosto já recortado.
- **H4 — Edge-sim (005).** Eu leio a lista do split `stream` de um manifesto em arquivo, sem precisar do banco.
- **H5 — Relatório.** Eu tenho pelo menos 5 figuras de EDA e tabelas com as contagens por split e por limiar.

## 3. Requisitos

### Entrada (ADR 0007)

- **R1 — Arquivos em `data/raw/`.**
  - UTKFace *Aligned & Cropped*: `data/raw/UTKFace.tar.gz`, ou a pasta já extraída `data/raw/UTKFace/`.
  - FG-NET: `data/raw/FGNET.zip`, ou a pasta já extraída `data/raw/FGNET/`.
  - O nome esperado de cada arquivo fica num arquivo versionado de fontes.
- **R2 — Integridade.** Cada fonte tem um SHA-256 esperado em `src/limiar/bootstrap/sources.json`.
  - Hash diferente: o comando falha.
  - Sem hash registrado (ainda "a confirmar"): o comando continua, avisa e grava o hash observado no relatório do bootstrap, para ser copiado para o `sources.json`.
  - Arquivo ausente: o comando falha com o caminho esperado e a origem documentada em `data/README.md`.
- **R3 — Extração segura.** Os arquivos compactados são extraídos para `data/interim/`. Uma entrada com caminho absoluto ou com `..` é recusada.

### UTKFace

- **R4 — Rótulos pelo nome do arquivo.**
  - Formato: `<idade>_<gênero>_<etnia>_<datahora>.jpg.chip.jpg`.
  - `sample_id`: `utkface:<idade>_<gênero>_<etnia>_<datahora>`.
  - Arquivo com nome fora do padrão, idade fora de 0–120, gênero fora de {0, 1} ou etnia fora de 0–4 é descartado, e o motivo é contado no relatório.
  - `sample_id` repetido: só a primeira ocorrência fica.
- **R5 — Sem novo recorte.** A versão *Aligned & Cropped* já vem recortada. `face_detector = 'precropped'`, `face_score` nulo, e o `file_path` aponta para o arquivo extraído.
- **R6 — Splits.**
  - 70% `train`, 10% `val`, 10% `test`, 10% `stream`.
  - Estratificados pelas 12 faixas de idade do paper (as mesmas da amostragem balanceada, spec 004, R7).
  - Seed 42, resultado determinístico.
  - O UTKFace não tem identificador de pessoa. A limitação vai para o relatório (Art. 5.2).
- **R7 — Folds.** k = 5, estratificados pelas mesmas faixas (rodízio sobre uma permutação com seed 42 dentro de cada faixa; ver plan), só no `train`. Nos outros splits, `fold` é nulo (constraint `ck_fold_only_train`).

### FG-NET

- **R8 — Rótulos.**
  - Formato do nome: `<pessoa:3 dígitos>A<idade:2 dígitos>[letra opcional].<jpg|JPG>`.
  - `subject_id` = os 3 dígitos; `sample_id` = `fgnet:<nome sem extensão>`.
  - Todas as amostras vão para o split `external_test` (ADR 0008). O LOPO usa `subject_id`.
- **R9 — Recorte com YuNet.**
  - Fica o rosto de maior score acima de 0,5.
  - O recorte é quadrado, centrado na caixa, com lado = maior lado da caixa × 1,5 (25% de margem de cada lado). A borda é replicada quando o quadrado passa da imagem.
  - O recorte é salvo em JPEG (qualidade 95) em `data/processed/fgnet/<nome>.jpg`.
  - Grava `face_detector = 'yunet'` e o `face_score`.
  - Imagem sem rosto é descartada e contada no relatório.
  - O detector é plugável, para os testes rodarem sem o modelo ONNX.
- **R10 — Pesos do YuNet.** O ONNX fica em `data/models/`. É baixado automaticamente se faltar, com SHA-256 conferido (ADR 0007). A URL e o hash ficam em `sources.json`.

### Saídas

- **R11 — Banco.** Upsert em `ml.bootstrap_sample` (contrato v1). Rodar de novo com as mesmas entradas não muda nada.
- **R12 — Manifesto.** `data/processed/manifest.csv` com as colunas do `ml.bootstrap_sample`, exceto `created_at`, uma linha por amostra. É escrito de forma atômica (arquivo temporário e `rename`).
- **R13 — Relatório.** `data/processed/bootstrap_report.json` com:
  - contagens por dataset e por split;
  - descartes por motivo;
  - hashes observados e verificados;
  - número de pessoas do FG-NET;
  - tempo de cada etapa;
  - versão do código (commit).
- **R14 — Sem imagens fora do volume.** Nada além de `data/` recebe imagens (Art. 2.3). O banco guarda só caminhos (Art. 2.2).
- **R15 — Banco opcional.** Com `--no-db`, o comando gera manifesto e relatório sem banco, para EDA e testes.

### EDA (Art. 7.4: lê só os dados preparados)

- **R16 — Comando `python -m limiar.eda`.** Lê o manifesto e gera em `reports/figuras/eda/` **6 figuras** e 2 tabelas (CSV):
  1. Distribuição de idades do UTKFace × FG-NET (histogramas normalizados).
  2. Distribuição de idades por split do UTKFace, para conferir a estratificação.
  3. Prevalência de "menor de T" para cada T ∈ {12, 13, 15, 16, 18, 21}, por split, com o n de positivos anotado (justifica o ADR 0006).
  4. Composição de gênero e etnia por faixa etária do Art. 4 (0–12, 13–17, 18–21, 22+), para a análise de viés.
  5. FG-NET: fotos por pessoa e faixa de idades coberta por pessoa (estrutura do LOPO).
  6. FG-NET: distribuição do `face_score` do YuNet (qualidade do recorte).
  - Tabelas: `contagens_por_split.csv` (dataset × split × faixa) e `positivos_por_limiar.csv` (split × T → n_pos, n_neg, prevalência).
- **R17 — Sem rostos nas figuras.** As figuras não mostram rostos: a licença não permite redistribuir (Art. 2.3).
- **R18 — Notebook.** `notebooks/01_eda.ipynb` chama as funções do pacote e comenta as figuras. Não reimplementa nada.

## 4. Critérios de aceite

| ID | Critério |
|---|---|
| CA1 | Com arquivos de exemplo gerados pelos testes (UTKFace e FG-NET em miniatura, compactados e em pasta), o comando gera manifesto, relatório e linhas no banco de teste |
| CA2 | Os nomes malformados do UTKFace (por exemplo `39_1_20170116174525125.jpg.chip.jpg`, sem etnia) são descartados com o motivo `nome_invalido` |
| CA3 | Os splits ficam a ±1 ponto percentual de 70/10/10/10 em cada faixa com 20 amostras ou mais. Duas execuções dão splits e folds idênticos. Nenhum `sample_id` aparece em dois splits |
| CA4 | Os folds 0–4 existem só no `train`, com tamanhos que diferem em no máximo 1 em cada faixa |
| CA5 | Um arquivo com SHA-256 diferente do esperado faz o comando sair com código ≠ 0 e citar o arquivo. Um arquivo compactado com `../` é recusado |
| CA6 | O recorte do FG-NET é quadrado, tem a margem do R9 e preenche a borda quando a caixa encosta na imagem (teste com detector falso). Imagem sem rosto entra em `descartes.sem_rosto` |
| CA7 | Rodar o comando duas vezes deixa `ml.bootstrap_sample` com as mesmas linhas e o mesmo conteúdo |
| CA8 | `python -m limiar.eda` gera as 6 figuras e as 2 tabelas a partir de um manifesto sintético |
| CA9 | Com os dados reais: o relatório traz as contagens do UTKFace (~23,7 mil válidas) e do FG-NET (1.002 imagens, 82 pessoas, menos os descartes), e os hashes ficam registrados em `sources.json` e `data/README.md` |

## 5. Fora do escopo

- CLAP2016 (extra, Art. 8).
- Limpeza de rótulos como a do paper (ele remove ~3 mil imagens com rótulo suspeito). Isso fica como limitação no relatório.
- Download automático dos datasets (ADR 0007).
