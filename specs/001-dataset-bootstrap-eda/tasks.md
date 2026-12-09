# 001 — Bootstrap do dataset e EDA: tarefas

Spec: [`spec.md`](spec.md) · Plano: [`plan.md`](plan.md)

As tarefas T01–T08 rodam só com dados de exemplo gerados nos testes. A T09 precisa dos arquivos reais em `data/raw/`.

- [x] **T01 — Fontes e integridade.** Escrever `sources.json` e `sources.py`.
  *Pronto quando:* há testes de hash certo, hash errado (falha citando o arquivo), hash "a confirmar" (avisa e registra) e arquivo ausente (mensagem com o caminho).

- [x] **T02 — Extração segura.** Escrever `archives.py`.
  *Pronto quando:* extrai `.tar.gz` e `.zip`, recusa `../` e caminhos absolutos, e não extrai de novo se o marcador existir (CA5).

- [x] **T03 — UTKFace.** Escrever `utkface.py`.
  *Pronto quando:* há testes para nomes válidos, os 3 malformados conhecidos, idade/gênero/etnia fora do intervalo e duplicata (CA2).

- [x] **T04 — Rostos e FG-NET.** Escrever `faces.py` e `fgnet.py`.
  *Pronto quando:* passam os testes de `square_crop` (quadrado, margem, borda replicada), de parser (com e sem letra, `.JPG`/`.jpg`) e de "sem rosto" com detector falso (CA6).

- [x] **T05 — Splits e folds.** Escrever `splits.py`.
  *Pronto quando:* CA3 e CA4 passam em 20 mil idades sintéticas com a distribuição do UTKFace.

- [x] **T06 — Manifesto e banco.** Escrever `store.py`.
  *Pronto quando:* o manifesto é escrito de forma atômica e o upsert é idempotente no Postgres descartável (CA7, marca `db`).

- [x] **T07 — CLI do bootstrap.** Escrever `run.py`.
  *Pronto quando:* CA1 passa de ponta a ponta com datasets em miniatura e detector falso, com e sem banco.

- [x] **T08 — EDA.** Escrever `eda/figures.py`, o comando `python -m limiar.eda` e `notebooks/01_eda.ipynb`.
  *Pronto quando:* CA8 passa e as figuras não contêm imagens de rosto.

- [x] **T09 — Dados reais.** Com os arquivos em `data/raw/`: rodar o bootstrap e a EDA, confirmar os hashes em `sources.json` e `data/README.md` e registrar as contagens e os descartes.
  *Pronto quando:* CA9 está cumprido.
  *Resultado (2026-12-09):* UTKFace com 23.703 válidas de 23.708; 5 descartes por `nome_invalido` (os 3 conhecidos sem etnia, mais `55_0_0_20170116232725357jpg.chip.jpg` e `24_0_1_20170116220224657 .jpg.chip.jpg`, com erro de digitação). Splits: train 16.593, val 2.370, test 2.369, stream 2.371. FG-NET com 998 de 1.002 imagens e as 82 pessoas; 4 sem rosto detectado (`038A00`, `042A04`, `048A11` e `082A00`); `face_score` mínimo 0,72, mediana 0,94. Bootstrap em 15 s. Hashes em `sources.json` e `data/README.md`.
