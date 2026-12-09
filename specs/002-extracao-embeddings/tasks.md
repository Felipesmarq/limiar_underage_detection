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

- [ ] **T05 — Confirmar pesos.** Baixar os pesos reais, conferir a origem e a licença, e levar os SHA-256 observados para o `weights.json` e o `data/README.md`.
  *Pronto quando:* o manifesto não tem mais nenhum "a confirmar".

- [ ] **T06 — Medir.** Rodar `--benchmark 500` com o FaRL real sobre o UTKFace (depende da 001 com dados reais) e registrar imagens/s e o tempo projetado no plan 000, seção 3.
  *Pronto quando:* o CA9 está registrado.

- [ ] **T07 — Extração completa.** Rodar a extração dos dois backbones sobre o bootstrap real.
  *Pronto quando:* toda amostra fora do split `stream` tem embedding FaRL e CLIP com o hash atual.
