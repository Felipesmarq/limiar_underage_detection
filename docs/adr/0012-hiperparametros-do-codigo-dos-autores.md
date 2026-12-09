# 0012 — Hiperparâmetros de treino tirados do código dos autores

Status: aceita; **substituída em parte pelo [ADR 0013](0013-epocas-pela-validacao.md)** (linha "Épocas") · Data: 2026-12-09 · Substitui em parte: ADR 0011 (linhas "Otimização" e "Faixas da Eq. 7") · Relacionado: docs/paper/metodo.md, specs/004 (R7, R8)

## Contexto

O ADR 0011 fixou valores próprios para o que o paper não publica (otimizador, taxa de aprendizado, batch, épocas e critério de parada). Os valores eram "não informados" porque a busca do arquivo de configuração no repositório dos autores falhou duas vezes:

- o caminho citado no README (`facebase/configs/<arquivo>`) dá 404;
- a página da pasta, montada por JavaScript, voltou vazia.

Pela API do GitLab, o arquivo apareceu numa subpasta: `facebase/configs/model_F/Overall06_224x224_FaRL_pretrained16_frozen_mlp256-512_over12-15-18-21_resample2_relgap0.1659.yaml`. Junto com `lib/training.py`, `lib/data_loaders.py`, `lib/age_weighted_loss.py`, `lib/model.py` e `train.py` (gitlab.com/gvis-lab/MultiAge, branch `main`), ele mostra a configuração real do modelo F.

**O que já batia com a nossa implementação:**
- **Tronco:** 512 → 256 → 512 com ReLU, sem compartilhar pesos.
- **Cabeças:** idade como classificação em 0–101; cabeças binárias com focal de α e γ nulos, que equivale a BCE; peso 1 em todas as perdas.
- **Gap relativo:** a idade inteira *a* fica fora da cabeça T quando |ln((a + 0,5)/T)| < 0,1659. Isso dá exatamente os intervalos da spec 004, R6, inclusive nas cabeças 13 e 16.
- **Amostragem:** mesmas faixas de idade, `WeightedRandomSampler` com reposição e N amostras por época.

Nada disso muda.

## Decisão

Ainda sem nenhum experimento com dados reais, adotamos os valores do código dos autores onde a nossa adaptação não os impede:

| Item | Antes (ADR 0011) | Agora (código dos autores) |
|---|---|---|
| Otimizador | Adam, lr 1e-3 | Adam, **lr 1e-4**, betas (0,9; 0,999), eps 1e-8 |
| Batch | 256 | **100** |
| Épocas | até 100, parando após 10 épocas sem melhora | **20 épocas**. A paciência de 50 nunca dispara em 20 épocas, então na prática não há parada antecipada |
| Melhor época | menor loss total de validação | **menor erro de validação**: MAE da idade (pela mediana da distribuição prevista, a decisão ótima para custo \|a − â\|) + soma das taxas de erro 0/1 das cabeças, com limiar 0,5. Em empate, fica a época mais recente (`<=`) |
| Peso de cada faixa na amostragem | 1/n | **1/(n + 10)**: a suavização ε = 10 do `age_equalized_weights` |

**Continua como no ADR 0011, com os motivos de lá:**
- **Sem augmentation.** Os autores usam jitter e espelho horizontal, mas os nossos embeddings são extraídos uma vez.
- **Última faixa de idade aberta: [50, ∞).** No código ela vai até 110, e uma idade fora das faixas quebraria o cálculo dos pesos. O UTKFace tem poucas imagens acima de 110.
- **Cabeças em "menor de T".** No código, as cabeças preveem "maior de T" (`over18`, alvo `idade >= T`). Com BCE, uma é o complemento da outra, então a decisão no ponto de operação é a mesma. Mantemos "menor de T", que é a convenção do contrato da API.

## Alternativas consideradas

- **Manter o ADR 0011:** os valores próprios são defensáveis, mas agora que a configuração real é conhecida, mantê-los afastaria a reprodução do paper sem motivo.
- **Ajustar épocas ou taxa de aprendizado ao tamanho menor do nosso treino:** seria uma escolha nossa sem base no paper. Fica para depois, se os resultados mostrarem subtreino, e só com um ADR.

## Consequências

- **Risco de subtreino.** Com ~16,6 mil imagens de treino (contra ~300 mil no paper), 20 épocas com batch 100 dão ~3,3 mil passos com taxa 1e-4. Se o modelo ficar subtreinado, isso aparece nos resultados e vai para as limitações do relatório. Não é motivo para mudar a configuração depois de ver o teste (Art. 4).
- **Protocolo B (LOPO no FG-NET, ADR 0008) é o mais afetado.** Cada rodada treina com ~890 imagens, ou ~180 passos com taxa 1e-4. Num teste com dados sintéticos (~100 amostras por rodada, ~40 passos), o MAE ficou em ~33 anos, ou seja, o modelo não aprendeu. Pelo ADR 0008, o protocolo B usa os mesmos hiperparâmetros do A, e isso não muda aqui. Se o subtreino aparecer nos dados reais, ele entra no relatório como resultado do protocolo, não como motivo para ajuste.
- **Código alterado:** `ExperimentConfig` (padrões), o treino (critério da melhor época) e a amostragem (ε).
- **Tempo:** cada seed fica mais rápida, com 20 épocas em vez de até 100.
