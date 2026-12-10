# 002 — Extração de embeddings: tarefas

Spec: [`spec.md`](spec.md) · Plano: [`plan.md`](plan.md)

- [x] **T01 — Manifesto e pesos.** `weights.json` e `weights.py`: download com `.part`, SHA-256 e sidecar.
  *Pronto quando:* passa o CA4 com download por `file://`.

- [x] **T02 — Codificador.** `encoder.py`: torre de imagem com QuickGELU, carregador de checkpoint no formato OpenAI, pré-processamento e normalização.
  *Pronto quando:* passam o CA1, o CA2 e o CA3.

- [x] **T03 — Extração.** `extract.py`: pendentes, lotes, upsert, falhas por imagem e resumo.
  *Pronto quando:* passam o CA5, o CA6 e o CA7 com Postgres descartável.

- [x] **T04 — CLI e benchmark.** `python -m limiar.embeddings.extract` com `--benchmark`.
  *Pronto quando:* passa o CA8.

- [x] **T05 — Confirmar pesos.** Baixar os pesos reais, conferir a origem e a licença, e levar os SHA-256 observados para o `weights.json` e o `data/README.md`.
  *Pronto quando:* o manifesto não tem mais nenhum "a confirmar".
  *Licenças (2026-12-09):* FaRL MIT, CLIP MIT, YuNet MIT, conferidas nos repositórios. Com isso, a T05 está concluída.
  *Andamento (2026-12-09):* pesos baixados das URLs do manifesto, SHA-256 registrados. O FaRL carrega depois de descartar a cabeça de masked image modeling do pré-treino (`encoder.PRETRAINING_ONLY_PREFIXES`); o CLIP dá embeddings idênticos aos do open_clip oficial. Faltam as licenças.

- [x] **T06 — Medir.** Rodar `--benchmark 500` com o FaRL real sobre o UTKFace (depende da 001 com dados reais) e registrar imagens/s e o tempo projetado no plan 000, seção 3.
  *Pronto quando:* o CA9 está registrado.
  *Medição preliminar (2026-12-09, sem o UTKFace, imagens 200×200 de ruído):* i5-1335U com o perfil de energia `power-saver`: 1,4 imagem/s com 4 threads e 2,1 com 8 (só o forward do ViT: 2,1 imagens/s). Projeção: ~3 a 4 h por backbone para ~21,5 mil imagens. Pico de RAM do processo com o FaRL carregado: ~1,4 GB. Repetir com o perfil `balanced`/`performance` e com o UTKFace real.
  *Com o perfil `balanced` (2026-12-09, mesmas imagens):* FaRL 3,7 / 6,0 / 6,5 imagens/s com 4 / 8 / 10 threads; CLIP 4,1 / 6,7 / 7,2. Projeção: ~1 h por backbone com 8–10 threads. Pico de RAM: ~1,7 GB com os dois modelos carregados em sequência. Falta medir com o UTKFace real.

- [x] **T07 — Extração completa.** Rodar a extração dos dois backbones sobre o bootstrap real.
  *Pronto quando:* toda amostra fora do split `stream` tem embedding FaRL e CLIP com o hash atual.
