# 004 — Reprodução do paper: tarefas

Spec: [`spec.md`](spec.md) · Plano: [`plan.md`](plan.md) · Pré-requisito: ADR 0011 aceito

As tarefas T01–T10 usam **só dados sintéticos** e podem ser feitas antes da 001 e da 002. As tarefas T11 em diante precisam dos embeddings reais.

## Bloco 1 — núcleo testável com dados sintéticos

- [x] **T01 — Pacote Python.** `pyproject.toml` com o pacote `limiar`, dependências fixadas (torch CPU, numpy, pandas, scikit-learn, mlflow, matplotlib, pytest) e `pip install -e .` funcionando.
  *Pronto quando:* `python -c "import limiar"` e `pytest` (vazio) rodam num venv limpo.

- [x] **T02 — Configurações.** `config.py` com o `ExperimentConfig` e as 9 configurações da tabela R13 como constantes.
  *Pronto quando:* um teste confere que as 9 configurações existem e batem com a tabela da spec.

- [x] **T03 — Dados sintéticos.** `data/synthetic.py`: embeddings 512-d normalizados, idades 0–80 com a distribuição do UTKFace aproximada, splits e folds.
  *Pronto quando:* a regressão linear sobre os sintéticos tem MAE < 3, ou seja, o sinal é recuperável.

- [x] **T04 — Modelo.** `models/multitask.py` com os troncos `ind` e `ws`, as cabeças e a `expected_age`.
  *Pronto quando:* há testes de forma das saídas e de contagem de parâmetros; o `ws` tem uma matriz só.

- [x] **T05 — Loss e gap.** `training/losses.py` com a máscara do gap, BCE/focal mascaradas e o α da Eq. 6.
  *Pronto quando:* passam os testes de idades na fronteira do gap para cada T da tabela R6, de focal com γ = 0 igual à BCE, e de nenhum NaN com zero itens válidos.

- [x] **T06 — Amostragem.** `training/sampling.py` com as faixas do R7 e o sampler semeado.
  *Pronto quando:* em 100 mil sorteios, a frequência de cada faixa fica a ±1 ponto percentual de 1/12, e a mesma seed dá a mesma sequência.

- [x] **T07 — Treino.** `training/trainer.py` com early stopping e restauração dos melhores pesos.
  *Pronto quando:* passam o CA3 (duas execuções idênticas) e um teste em que a paciência para o treino antes de 100 épocas.

- [x] **T08 — Ponto de operação e métricas.** `evaluation/operating_point.py` e `metrics.py`.
  *Pronto quando:* há testes com casos feitos à mão (recall exatamente 0,99, empates, n_pos pequeno) e as métricas batem com o `sklearn` nos casos comuns.

- [x] **T09 — Gráficos.** `evaluation/plots.py`.
  *Pronto quando:* gera os 3 tipos de figura em PNG sem display (backend Agg).

- [x] **T10 — Pacote servível e CLI.** `serving/pyfunc.py` e `experiments/run.py --synthetic`, logando num MLflow local temporário.
  *Pronto quando:* passam o CA2 e o CA6 com dados sintéticos e o CA1 (testes unitários < 60 s).

## Bloco 2 — dados reais (precisa de 001 e 002)

- [x] **T11 — Carregamento real.** `data/embeddings.py` lendo do Postgres, com o cache `.npz` e as checagens de hash e de vazamento (plan, seção 2).
  *Pronto quando:* carrega os splits do UTKFace e do FG-NET com as contagens esperadas da 001, e aborta se um `sample_id` estiver em dois splits (teste com banco de teste).

- [x] **T12 — Experimento 04.** Rodar as 6 configurações × 5 seeds no MLflow do compose (Fase A da 010).
  *Pronto quando:* parte do CA4 (experimento 04) está cumprida e o tempo por seed foi medido (CA8).

- [x] **T13 — Experimentos 05 e 06.** Rodar `F6`, `F-clip` e `F6-clip`.
  *Pronto quando:* o CA4 está completo.

- [x] **T14 — Protocolo B.** `experiments/lopo.py` para `m0` e `F`.
  *Pronto quando:* o CA5 está cumprido.

- [x] **T15 — Registro.** `experiments/register.py` registra a melhor seed de `F` (ou `F6`, se H4 se confirmar) por F2@18 na validação.
  *Pronto quando:* o modelo aparece em `limiar-multitask` com os metadados do R17, e o CA6 passa com os dados reais.

- [x] **T16 — Hipóteses.** `experiments/hypotheses.py` gera a tabela H1–H5.
  *Pronto quando:* `reports/tabelas/hipoteses_004.md` existe com números e `run_id`s (CA7).
