# O método do paper, para reprodução

Referência: C. Gaul, E. Fidalgo, E. Alegre, R. Alaiz Rodríguez, E. Pérez Corral. *Underage Detection through a Multi-Task and MultiAge Approach for Screening Minors in Unconstrained Imagery*. arXiv:2506.10689v2 (nov. 2025). Licença CC BY-NC-ND 4.0. Código: `gitlab.com/gvis-lab/MultiAge` (MIT, fork do benchmark de Paplhám & Franc).

Este documento é um resumo técnico **com paráfrase**, feito para guiar a reprodução. Não substitui a leitura do paper. Cada item indica a seção de origem e a confiança:

- **[V]** lido no texto do paper;
- **[R]** lido no README do código;
- **[I]** inferido por nós;
- **[—]** não informado pelo paper nem pelo código consultado.

## 1. Arquitetura

| Item | O que o paper faz | Fonte |
|---|---|---|
| Backbone | Encoder de imagem do FaRL, ViT-B/16 (12 blocos, largura 768, ~87M parâmetros), **congelado** | §4, §4.1 [V] |
| Checkpoint | `FaRL-Base-Patch16-LAIONFace20M-ep16`, exportado em TorchScript | README [R] |
| Entrada | Rosto alinhado, 224×224 | §4.1 [V] |
| Embedding | Saída projetada e normalizada do FaRL, z ∈ ℝ⁵¹², usada como entrada das cabeças | §4.1 [V] |
| Detector / alinhamento / margem | Feitos pelo `prepare_alignment.py` do benchmark de Paplhám & Franc, sem detalhes no texto | [—] |
| Normalização (média/desvio) | — | [—] |
| Augmentation | Recorte aleatório, espelhamento horizontal, escala | §4.1 [V] |
| Tronco WS (modelo D) | Uma matriz W ∈ ℝ^{512×512} aplicada duas vezes, com ReLU depois de cada uma | Eq. 1 [V] |
| Tronco IND (modelo F) | W₁ ∈ ℝ^{m×512}, W₂ ∈ ℝ^{512×m}, ReLU depois de cada uma; m ∈ {128, 256, 512}. O modelo final usa **m = 256** | Eq. 2, Tab. 7 [V]; nome do config [R] |
| Cabeça de idade | Softmax sobre **102 classes (0 a 101 anos)**; a idade predita é o **valor esperado** da distribuição; loss de **entropia cruzada** | Eq. 3 [V] |
| Cabeças de menoridade | Uma logística por limiar T ∈ {12, 15, 18, 21}, p_T = σ(w_Tᵀo + b_T), sobre a mesma saída o do tronco | Eq. 4 [V] |
| Dropout, normalização de camada | — | [—] |

## 2. Treino

| Item | O que o paper faz | Fonte |
|---|---|---|
| Classe positiva | **Menor de T anos** é a classe 1 | Eq. 8 [V]. A legenda da Fig. 7 fala em "probabilidade de maior de idade = 0,5", o que contradiz. Seguimos a Eq. 8 [I] |
| Loss das cabeças | **Modelos finais: BCE** (focal com γ = 0 e α = 1). A focal com γ = 2 e o α da Eq. 6 foram testados e **não ajudaram** | §4.2, §5.3.1, §5.3.2, Tab. 7 [V] |
| α da Eq. 6 (só na ablação) | α = √(N_maioria / N_minoria) para a classe minoritária | Eq. 6 [V] |
| Amostragem balanceada por idade | 12 faixas com fronteiras em 4, 8, 12, 16, 20, 24, 28, 32, 36, 42 e 50. Cada imagem é sorteada com probabilidade ∝ 1 / (tamanho da sua faixa), então todas as faixas pesam igual | §4.2, Eq. 7 [V] |
| Reamostragem × α | Reamostragem sozinha é melhor que reamostragem + α | §5.3.2 [V] |
| Age gap fixo | Para a cabeça T, idades em [T − G, T + G) saem **da loss daquela cabeça** (continuam treinando o tronco e as outras cabeças). G ∈ {1, 2, 3} testados | Eq. 8, Tab. 7 [V] |
| **Age gap relativo (modelo F)** | 12: [−2, +2]; 15: [−2, +3]; 18: [−3, +3]; 21: [−3, +4] | Eq. 9 [V]. Se os limites são abertos ou fechados não está claro |
| Gap na avaliação | Descrito só para a loss de treino | [—]; ver ADR 0011 |
| Peso entre a loss de idade e as das cabeças | — | [—] |
| Otimizador, taxa de aprendizado, batch, épocas, weight decay, early stopping, seed | — (o arquivo de configuração do repositório não estava acessível) | [—] |
| Dados de treino | AFAD, AgeDB, CLAP2016, MORPH II e UTKFace (o CACD2000 foi retirado nos modelos finais), com limpeza de rótulos. ~303 mil imagens de treino, 60 mil de validação, 109 mil de teste | §3.1, §5.3.1 [V] |

## 3. Avaliação

| Item | O que o paper faz | Fonte |
|---|---|---|
| Testes | ASORES-39k (teste restrito, 38.924 imagens de 7 datasets, inclusive FG-NET e UTKFace) e ASWIFT-20k (20.560 imagens "difíceis": pose, iluminação, expressão) | §3.2 [V] |
| Métricas | MAE para idade; precisão, recall, F1 e **F2** para as cabeças; taxa de falso adulto = FN / (TP + FN) | §5.3 [V] |
| Ponto de operação | Limiar de decisão para **recall 0,99** (falso adulto = 1%), escolhido **no próprio ASORES-39k**, o mesmo conjunto onde o F2 é reportado | §5.3.2 [V] |
| Baseline (modelo 0) | FaRL + MLP só de idade (Paplhám & Franc). A decisão é "idade predita < τ"; para falso adulto de 1% no T = 18, τ precisou subir para ~32 anos | §5.1, §5.3.1 [V] |

## 4. Resultados de referência (F2 com recall 0,99)

| Modelo | ASORES T12 | T15 | T18 | T21 | MAE | ASWIFT T12 | T15 | T18 | T21 | MAE |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 — só idade | 0,748 | 0,752 | 0,801 | 0,846 | 4,175 | 0,666 | 0,689 | 0,742 | 0,830 | 4,818 |
| D — WS, reamostragem | 0,959 | 0,938 | 0,875 | 0,875 | 4,062 | 0,933 | 0,909 | 0,813 | 0,851 | 4,468 |
| F — IND-256, reamostragem, gap relativo | 0,965* | 0,951* | 0,857 | 0,875* | 4,068 | 0,955* | 0,916* | 0,833 | 0,854* | 4,475* |

Fonte: Tab. 6 [V]. Valores com * vêm de um resumo da página e não foram conferidos no texto; os do F em T18 e os MAEs batem com o abstract.

**Leitura:** o ganho grande está nas cabeças 12 e 15 (+0,21 a +0,29 de F2). Na 18 o ganho é menor (+0,06 a +0,09) e na 21 é pequeno. O MAE quase não muda: a multitarefa melhora a detecção sem piorar a idade.

**Nossos números não são comparáveis aos do paper.** Treinamos só com o UTKFace (~16,6 mil imagens contra ~300 mil) e testamos em UTKFace-teste e FG-NET, não no ASORES nem no ASWIFT. O que buscamos reproduzir é a **direção** dos efeitos (ver spec 004, hipóteses).

## 5. Pontos fracos do paper que a nossa versão corrige

1. **Limiar escolhido no teste** (§5.3.2). Escolhemos na validação e aplicamos sem ajuste no teste (constituição Art. 4, ADR 0006). O nosso recall no teste pode ficar abaixo de 0,99, e isso é resultado, não defeito.
2. **Ambiguidade da classe positiva** (Eq. 8 × Fig. 7). Fixamos p_T = P(idade < T), igual ao contrato da API.
3. **Hiperparâmetros não publicados.** Fixamos e publicamos os nossos (ADR 0011).

## Fontes

- [arXiv 2506.10689 (abstract)](https://arxiv.org/abs/2506.10689v2)
- [arXiv 2506.10689v2 (HTML)](https://arxiv.org/html/2506.10689v2)
- [MultiAge — README](https://gitlab.com/gvis-lab/MultiAge/-/raw/main/README.md)
- [Facial-Age-Estimation-Benchmark (Paplhám & Franc)](https://github.com/paplhjak/Facial-Age-Estimation-Benchmark)
