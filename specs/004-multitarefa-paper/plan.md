# 004 — Reprodução do paper: plano

Status: **aprovada** · Spec: [`spec.md`](spec.md) · ADR: 0011

## 1. Arquivos

Todo o código fica no pacote compartilhado `src/limiar/` (plan 000, seção 6). A DAG `train_models` (007) e os notebooks chamam os mesmos comandos.

| Arquivo | Responsabilidade |
|---|---|
| `pyproject.toml` | Pacote `limiar` instalável (`pip install -e .`), dependências fixadas, PyTorch CPU (Art. 7.2). Criado aqui se a 001 ainda não tiver criado |
| `src/limiar/config.py` | `ExperimentConfig` (dataclass congelada): backbone, tronco, m, cabeças, reamostragem, gap, loss, seed e hiperparâmetros do R8. As configurações do R13 ficam como constantes nomeadas |
| `src/limiar/data/embeddings.py` | Carrega `(X, idade, split, fold, subject_id)` do Postgres (`ml.bootstrap_embedding` com `ml.bootstrap_sample`) para numpy, com cache em `.npz` no volume `data/` indexado por backbone e `weights_sha256` |
| `src/limiar/data/synthetic.py` | Gera embeddings sintéticos L2-normalizados com idade recuperável (R19) |
| `src/limiar/models/multitask.py` | `MultiAgeNet(nn.Module)`: troncos `ind`/`ws`, cabeça de idade (102), cabeças binárias; `expected_age()` |
| `src/limiar/training/sampling.py` | Faixas de idade (R7) e `WeightedRandomSampler` com gerador semeado |
| `src/limiar/training/losses.py` | `gap_mask(ages, T, g)`, BCE/focal mascaradas, `alpha_eq6()`, loss total |
| `src/limiar/training/trainer.py` | Laço de treino, early stopping e restauração dos melhores pesos; devolve o modelo e o histórico |
| `src/limiar/evaluation/operating_point.py` | `threshold_for_recall(scores_pos, recall=0.99)` (R10) e as decisões do modelo 0 (idade < τ e probabilidade acumulada) |
| `src/limiar/evaluation/metrics.py` | Métricas do R11; devolve um dict plano para o MLflow e um `metrics.json` |
| `src/limiar/evaluation/plots.py` | Matrizes de confusão, curvas PR e resíduos (matplotlib, backend Agg) |
| `src/limiar/serving/pyfunc.py` | `LimiarMultitaskModel(mlflow.pyfunc.PythonModel)`: carrega o state dict e os metadados e devolve um DataFrame `predicted_age, p_12, …` |
| `src/limiar/experiments/run.py` | CLI: `python -m limiar.experiments.run --experiment 04-multitarefa [--runs F,m0] [--seeds 42-46] [--synthetic]` |
| `src/limiar/experiments/lopo.py` | CLI do protocolo B (R14) |
| `src/limiar/experiments/register.py` | CLI do R18: escolhe a seed pela validação e registra em `limiar-multitask` |
| `src/limiar/experiments/hypotheses.py` | Lê os runs no MLflow e gera `reports/tabelas/hipoteses_004.md` (CA7) |
| `tests/unit/…` | Testes do R19 |
| `tests/integration/test_train_synthetic.py` | CA2, CA3 e CA6 com dados sintéticos e MLflow local num diretório temporário |

## 2. Decisões de implementação

- **Treino em batch sobre tensores em memória.** 16,6 mil × 512 floats ≈ 34 MB. Cada época sorteia N índices com o `WeightedRandomSampler` e percorre em batches de 256, sem `DataLoader` com workers, o que evita custo de multiprocessamento e não-determinismo.
- **Determinismo:** `torch.manual_seed`, `np.random.default_rng(seed)`, `torch.use_deterministic_algorithms(True)` e `torch.set_num_threads` fixo. O número de threads entra nos parâmetros do run, porque pode mudar os últimos dígitos.
- **Máscara do gap:** `valid_T = (a < T + g₋) | (a ≥ T + g₊)`; alvo `y_T = a < T`. Com zero válidos no batch, L_T = 0, para não gerar NaN.
- **Focal (ablação):** implementação própria sobre logits, numericamente estável via `logsigmoid`. O α da Eq. 6 é calculado no treino, uma vez por cabeça, depois do gap.
- **Ponto de operação:** com n_pos positivos na validação, ordena os escores em ordem decrescente e pega o de índice ⌈0,99·n_pos⌉ − 1. O desempate segue a regra `p ≥ t*`, coerente com `ck_is_minor_consistent` do contrato. O t* é gravado já arredondado para float32 (comentário no `01_schema.sql`).
- **Modelo 0 no formato da API:** p_T = Σ_{a<T} softmax(a), então o mesmo `pyfunc` serve os dois modelos. A decisão "idade < τ" do paper é só uma métrica de relatório.
- **Parâmetros do MLflow:** todos os campos do `ExperimentConfig`, `backbone_weights_sha256`, `git_commit`, `n_train`, `n_val` e `torch_num_threads`. Tags: `hipotese` (H1–H5) e `protocolo` (`A` ou `B`).
- **Validação dos dados:** antes de treinar, confere que todos os embeddings do backbone têm o mesmo `weights_sha256` e que nenhum `sample_id` aparece em dois splits. Se algo falhar, o run aborta (Art. 5).

## 3. Estimativa de custo

Uma época do `F`: ~65 batches × (forward + backward de um MLP de ~0,3M parâmetros) leva menos de 1 s em CPU. Com até 100 épocas, são ~1–2 min por seed. A tabela R13 tem 9 configurações × 5 seeds = 45 treinos, então ~1–1,5 h no total. O protocolo B soma 2 × 82 treinos pequenos (~1 mil imagens), poucos minutos. Cabe no CA8 com folga; a medição real vai para o relatório.

## 4. Riscos

- **Poucos positivos na validação nas cabeças 13, 15 e 16.** O UTKFace tem poucas imagens entre 13 e 17 anos. Com 10% de validação, n_pos para T = 13 pode ficar em algumas centenas, e o t* fica instável. As contagens são publicadas (R11) e entram na discussão.
- **Gap largo apaga muitos dados em cabeças raras.** Na cabeça 18 com [−3, +3], as idades 15 a 20 saem da loss dessa cabeça. Isso é esperado no paper. A ablação `F-sem-gap` mostra o efeito.
- **FG-NET com outra distribuição:** a maioria das fotos é de menores. A precisão no FG-NET não é comparável à do UTKFace (ADR 0008), então as tabelas mostram a prevalência ao lado.
