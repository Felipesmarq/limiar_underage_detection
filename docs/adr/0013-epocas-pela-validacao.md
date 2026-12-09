# 0013 — Número de épocas decidido pela validação

Status: aceita · Data: 2026-12-09 · Substitui em parte: ADR 0012 (linha "Épocas") · Relacionado: specs/004 (R8), ADR 0006, ADR 0008, constituição Art. 4

## Contexto

O ADR 0012 adotou as 20 épocas do código dos autores e previu um risco de subtreino: eles treinam com ~300 mil imagens, e nós com ~16,6 mil. A primeira rodada com dados reais confirmou o risco. Em **todas** as 45 seeds dos experimentos 04–06, a melhor época foi a 19 ou a 20. O erro de validação ainda caía quando o treino parou.

Para decidir o número de épocas sem olhar o teste, treinamos uma seed (42) de cada modelo principal por 300 épocas, sem parada antecipada, usando **só treino e validação**. O critério de seleção dos autores é o erro de validação (MAE pela mediana + erro 0/1 de cada cabeça):

| Modelo | Erro de validação na época 20 | Melhor erro (época) | Primeira época a ≤ 1% do melhor | Maior sequência sem melhorar antes do melhor |
|---|---|---|---|---|
| m0 | 4,537 | 4,328 (192) | 110 | 32 |
| F | 5,479 | 4,681 (156) | 111 | 34 |
| D | 5,350 | 4,678 (111) | 77 | 14 |
| F6 | 5,737 | 4,744 (156) | 111 | 13 |
| F-clip | 5,321 | 4,462 (279) | 96 | 69 |

Com 20 épocas, o modelo F ficou 17% acima do melhor erro que alcança. Os modelos chegam a menos de 1% do melhor entre as épocas 77 e 111, e depois a curva fica quase plana.

## Decisão

- **Máximo de 300 épocas.** Todo modelo da sondagem chega perto do seu melhor bem antes disso.
- **Paciência de 50 épocas**, o valor do código dos autores, com a mesma regra: parar quando a época atual passa da melhor em mais de 50. Ela só não disparava antes porque o limite era de 20 épocas.
- **Tudo o mais do ADR 0012 continua:** Adam, lr 1e-4, batch 100, melhor época pelo erro de validação (empate fica com a época mais recente), peso das faixas 1/(n + 10).
- **O protocolo B (LOPO no FG-NET) usa a mesma regra,** como pede o ADR 0008. Com a paciência, cada rodada para quando a sua validação deixa de melhorar.

## Transparência (Art. 4)

O número de épocas foi decidido só com o conjunto de validação, como o Art. 4 permite. Mas a rodada 1 (20 épocas) **já tinha produzido números de teste**, e nós os vimos antes desta decisão. Por isso:

- a rodada 1 fica no MLflow e em `reports/tabelas/hipoteses_004_rodada1_20epocas.md`;
- o relatório mostra as duas rodadas lado a lado e explica a mudança;
- nenhum outro hiperparâmetro é mexido.

## Alternativas consideradas

- **Manter 20 épocas e reportar o subtreino:** compararia modelos pela velocidade de convergência, não pela qualidade.
- **Aumentar a taxa de aprendizado:** convergiria em menos épocas, mas mudaria um valor do código dos autores sem evidência a favor.
- **Fixar a época de cada modelo pela sondagem:** a sondagem usou uma seed só. A paciência deixa cada seed e cada rodada do LOPO pararem no próprio ponto.

## Consequências

- O treino fica mais longo: na sondagem, ~110 a ~280 épocas em vez de 20. As otimizações do commit `c2caa3b` (1 thread, seeds e rodadas do LOPO em paralelo) compensam boa parte disso.
- Os experimentos 04–06, o protocolo B, o registro do modelo e a tabela de hipóteses são refeitos. A versão 1 do `limiar-multitask` continua no registro, com o histórico.
