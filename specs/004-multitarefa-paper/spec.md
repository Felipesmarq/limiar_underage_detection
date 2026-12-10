# 004 — Reprodução do paper e contribuições

Status: **concluída** · Depende de: 001 (amostras e splits), 002 (embeddings FaRL e CLIP), constituição Art. 4–6, ADRs 0001, 0005, 0006, 0008, 0011 · Método: [`docs/paper/metodo.md`](../../docs/paper/metodo.md)

## 1. Por quê

É o centro do trabalho: 30% da nota, segundo o plano 000. O paper afirma que treinar cabeças binárias de menoridade junto com a estimativa de idade detecta menores muito melhor do que estimar a idade e comparar com um limiar, sem piorar o erro de idade. Esta spec verifica se esse efeito aparece numa versão em escala reduzida e em CPU, e acrescenta duas contribuições:

- **a)** cabeças para 13 e 16 anos;
- **b)** troca do backbone FaRL pelo CLIP ViT-B/16.

## 2. Hipóteses (fixadas antes dos experimentos, Art. 4)

Comparações em **F2 no ponto de operação com recall 0,99**, com o limiar escolhido na validação. Média de 5 seeds. Uma diferença "conta" quando a média supera a do outro modelo por mais de um desvio-padrão combinado.

| ID | Hipótese | Origem |
|---|---|---|
| H1 | O modelo F supera o modelo 0 nas cabeças 12 e 15, no UTKFace-teste e no FG-NET | Tab. 6 do paper: maior ganho em 12 e 15 |
| H2 | O MAE do modelo F não é pior que o do modelo 0 em mais de 0,3 ano | Tab. 6: MAE praticamente igual |
| H3 | O ganho de F sobre 0 nas cabeças 18 e 21 é menor que nas cabeças 12 e 15 | Tab. 6 |
| H4 | Com as cabeças 13 e 16, o F2 das cabeças 12, 15, 18 e 21 não cai mais de 0,01; nas cabeças 13 e 16, F supera o modelo 0 | Contribuição a) |
| H5 | Com a mesma configuração, o FaRL supera o CLIP em F2 nas quatro cabeças originais e em MAE | Contribuição b); o FaRL foi pré-treinado em rostos |

Toda hipótese é reportada como confirmada ou não, com os números. Nenhuma configuração muda depois de ver os resultados de teste.

## 3. Histórias

- **H-a — Autor do relatório.** Quero uma tabela "modelo 0 × D × F" com F2, precisão e recall por cabeça e MAE, em UTKFace-teste e FG-NET, com o `run_id` de cada número (Art. 6.3).
- **H-b — Pipeline.** A DAG `train_models` (spec 007) quer rodar os experimentos 04, 05 e 06 por comando, sem notebook, e receber um modelo registrado que a API (spec 008) consiga servir.
- **H-c — Desenvolvedor.** Quero testar treino e avaliação com embeddings sintéticos, antes de o pipeline de dados (001 e 002) existir.

## 4. Requisitos

### Modelo (fiel ao paper, ADR 0011)

- **R1 — Entrada.** Embedding de 512 dimensões, L2-normalizado, de `ml.bootstrap_embedding`, com um backbone por run.
- **R2 — Tronco.** Duas variantes:
  - `ind` (o padrão): ReLU(W₂ · ReLU(W₁ · z)), W₁ de 512 para m, W₂ de m para 512, com m = 256;
  - `ws`: ReLU(W · ReLU(W · z)), com a mesma W de 512×512.
- **R3 — Cabeça de idade.** Linear para 102 classes (0–101) e softmax. A idade predita é Σ a·p(a). Loss de entropia cruzada, com alvo truncado em 101.
- **R4 — Cabeças de menoridade.** Uma logística por limiar T, p_T = P(idade < T), sobre a saída do tronco. Os conjuntos de limiares são {12, 15, 18, 21} (paper) e {12, 13, 15, 16, 18, 21} (contribuição a).
- **R5 — Loss total.** L = CE_idade + Σ_T L_T, com L_T = BCE (padrão) ou focal (γ = 2, α da Eq. 6, só na ablação). Cada L_T é mascarada pelo age gap da cabeça (R6) e calculada como média sobre os itens válidos do batch.
- **R6 — Age gap relativo.** A cabeça T ignora idades **a** com T + g₋ ≤ a < T + g₊:

  | T | 12 | 13 | 15 | 16 | 18 | 21 |
  |---|---|---|---|---|---|---|
  | [g₋, g₊] | [−2, +2] | [−2, +2] | [−2, +3] | [−2, +3] | [−3, +3] | [−3, +4] |

  As cabeças 13 e 16 não existem no paper e usam os valores dos vizinhos (ADR 0011). O gap vale só no treino.
- **R7 — Amostragem balanceada por idade.** Faixas [0,4), [4,8), [8,12), [12,16), [16,20), [20,24), [24,28), [28,32), [32,36), [36,42), [42,50), [50,∞). Peso de cada amostra = 1 / (tamanho da faixa + 10), a suavização do código dos autores (ADR 0012). Sorteio com reposição, N sorteios por época (N = tamanho do treino).
- **R8 — Otimização (ADR 0012, código dos autores; épocas pelo ADR 0013).** Adam, lr = 1e-4, batch 100, até 300 épocas, parando quando a época atual passa da melhor em mais de 50 (a paciência dos autores). Ao fim, restaura os pesos da época com o menor **erro de validação**: MAE da idade (mediana da distribuição prevista) + soma das taxas de erro 0/1 das cabeças no limiar 0,5. Em empate, fica a época mais recente. Seeds 42 a 46 em `torch`, `numpy` e `random` (Art. 5.4). O treino é determinístico em CPU para uma mesma seed.

### Baseline (modelo 0)

- **R9.** Mesmo tronco `ind`, só a cabeça de idade, sem reamostragem e sem cabeças binárias.
  - **Decisão principal, a do paper:** "menor de T" se a idade predita < τ_T, com τ_T escolhido na validação para recall 0,99.
  - **Decisão secundária:** P(idade < T) = Σ_{a<T} p(a), comparada com um limiar escolhido do mesmo jeito. É a forma que a API serve.

### Ponto de operação e métricas (Art. 4, ADR 0006)

- **R10 — Limiar de operação.** Para cada cabeça, o limiar t* é o **maior** t com recall ≥ 0,99 na validação. Isso equivale ao ⌈0,99·n_pos⌉-ésimo maior escore entre os positivos da validação. O t* fica gravado no modelo e é aplicado sem mudança nos testes.
- **R11 — Métricas por run** (validação, UTKFace-teste, FG-NET):
  - **Idade:** MAE, RMSE e MAE por faixa (0–12, 13–17, 18–21, 22+).
  - **Cada cabeça:** F2, precisão, especificidade e recall em t*; PR-AUC; recall, precisão e F2 no limiar 0,5; e as contagens n_pos e n_neg.
- **R12 — Artefatos por run:** matriz de confusão por cabeça em t*, curvas PR, gráfico de resíduos de idade e um `metrics.json` com tudo do R11.

### Experimentos (MLflow, Art. 6)

- **R13 — Configurações fixadas desde já.** Cada uma roda 5 seeds.

  | Experimento | Run | Backbone | Tronco | Cabeças | Reamostragem | Gap | Loss das cabeças |
  |---|---|---|---|---|---|---|---|
  | `04-multitarefa` | `m0` | FaRL | ind | só idade | não | — | — |
  | | `D` | FaRL | ws | 12/15/18/21 | sim | não | BCE |
  | | `F` | FaRL | ind | 12/15/18/21 | sim | relativo | BCE |
  | | `F-sem-gap` | FaRL | ind | 12/15/18/21 | sim | não | BCE |
  | | `F-sem-reamostragem` | FaRL | ind | 12/15/18/21 | não | relativo | BCE |
  | | `F-focal` | FaRL | ind | 12/15/18/21 | sim | relativo | focal γ=2, α Eq. 6 |
  | `05-cabecas-13-16` | `F6` | FaRL | ind | 12/13/15/16/18/21 | sim | relativo | BCE |
  | `06-backbone-clip` | `F-clip` | CLIP | ind | 12/15/18/21 | sim | relativo | BCE |
  | | `F6-clip` | CLIP | ind | 12/13/15/16/18/21 | sim | relativo | BCE |

- **R14 — Protocolo B (ADR 0008).** `m0` e `F` no Leave-One-Person-Out do FG-NET, com os mesmos hiperparâmetros e a seed 42. Em cada fold, 8 das 81 pessoas de treino vão para a validação (early stopping e t*). Métricas agregadas sobre as 82 pessoas deixadas de fora.
- **R15 — Teste uma vez.** As métricas de teste saem no mesmo run, mas nenhuma escolha usa esses números. A tabela R13 está fixada nesta spec, e mudá-la depois de ver resultados exige ADR.
- **R16 — Run agregado.** Para cada configuração, um run-pai guarda a média e o desvio-padrão das 5 seeds; as seeds ficam como runs-filhos.

### Modelo servível

- **R17 — Pacote do modelo.** Cada run de seed loga um modelo MLflow `pyfunc`. Ele recebe uma matriz n×512 e devolve `predicted_age` e `p_<T>` para cada cabeça. Os metadados dizem o backbone, o `weights_sha256`, o `embedding_dim`, as cabeças com seus `operating_threshold` e as métricas de validação, exatamente os campos de `ModelInfo` em `contracts/api/openapi.yaml`.
- **R18 — Registro.** Um comando registra no Model Registry (`limiar-multitask`) a seed com maior F2@18 na **validação** de uma configuração escolhida. Promover a `champion` é responsabilidade da spec 007.

### Testabilidade

- **R19.** Todo o código roda com embeddings sintéticos (idade codificada no vetor e ruído). Há testes unitários para:
  - a máscara do gap;
  - os pesos da amostragem;
  - o t* do ponto de operação;
  - a idade esperada;
  - a focal loss com γ = 0 igual à BCE;
  - o pacote pyfunc devolvendo o mesmo que o modelo em memória.

## 5. Critérios de aceite

| ID | Critério |
|---|---|
| CA1 | Os testes unitários do R19 passam em CPU em menos de 60 s |
| CA2 | Em dados sintéticos, `F` treina até o fim e chega a MAE < 3 anos e F2@18 > 0,8 no conjunto sintético de teste (prova de que o laço funciona, sem valor científico) |
| CA3 | A mesma seed e os mesmos dados dão métricas idênticas em duas execuções |
| CA4 | Com os embeddings reais da 002, os experimentos 04, 05 e 06 têm todos os runs da tabela R13 no MLflow, cada um com as métricas do R11 e os artefatos do R12 |
| CA5 | O protocolo B do R14 roda para `m0` e `F` e registra as métricas agregadas |
| CA6 | Um modelo registrado é carregado com `mlflow.pyfunc.load_model` num processo novo e devolve as mesmas predições do treino para 100 embeddings de validação |
| CA7 | Existe uma tabela (CSV ou Markdown, gerada a partir do MLflow) com as hipóteses H1–H5, cada uma marcada como confirmada ou não, com os números e os `run_id`s |
| CA8 | Treinar uma seed de `F` no UTKFace real leva menos de 10 minutos no hardware de referência (o tempo medido é registrado) |

## 6. Fora do escopo

- Ajuste fino (fine-tuning) do backbone.
- Augmentation (ADR 0011).
- Busca de hiperparâmetros para o MLP multitarefa: o Optuna fica no experimento 03, com os modelos clássicos.
- Treino com outros datasets do paper (AFAD, AgeDB, MORPH, CLAP2016). O CLAP2016 é extra (Art. 8).
