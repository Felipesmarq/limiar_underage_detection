# 0011 — Adaptações da reprodução do paper

Status: aceita; **substituída em parte pelo [ADR 0012](0012-hiperparametros-do-codigo-dos-autores.md)** (linhas "Otimização" e "Faixas da Eq. 7") · Data: 2026-12-02 · Relacionado: docs/paper/metodo.md, specs/004, constituição Art. 4, 5 e 8

## Contexto

O plano 000 descrevia a reprodução como "loss focal reponderada por α e amostragem balanceada por idade". A leitura do paper (ver `docs/paper/metodo.md`) mostra três coisas:

1. **A configuração final é diferente:** as cabeças usam **BCE**, a focal com α foi testada e não ajudou, a cabeça de idade é uma **softmax de 102 classes** e o modelo F usa um **age gap relativo**.
2. **Faltam valores:** otimizador, taxa de aprendizado, batch, épocas, early stopping e peso entre as losses não estão no texto, e o arquivo de configuração do código estava inacessível.
3. **Escala e protocolo não cabem aqui:** o paper treina com ~300 mil imagens de 5 datasets e testa no ASORES/ASWIFT. Nós temos CPU e escopo enxuto (Art. 1 e 8).

## Decisão

**Reproduzir fielmente:**

- FaRL ViT-B/16 congelado, checkpoint `FaRL-Base-Patch16-LAIONFace20M-ep16`, embedding projetado de 512 dimensões;
- tronco IND com m = 256 (modelo F) e WS (modelo D) como ablação;
- cabeça de idade com softmax de 102 classes, valor esperado e entropia cruzada;
- cabeças T ∈ {12, 15, 18, 21} com BCE e classe positiva = menor de T;
- amostragem balanceada nas 12 faixas da Eq. 7;
- age gap relativo da Eq. 9;
- baseline "só idade" com decisão por idade predita < τ.

**Adaptar, com o motivo registrado:**

| Ponto | Paper | Nós | Motivo |
|---|---|---|---|
| Dados de treino | 5 datasets, ~300 mil imagens | UTKFace treino (~16,6 mil) | Escopo (Art. 8) e CPU |
| Teste | ASORES-39k, ASWIFT-20k | UTKFace-teste e FG-NET (ADR 0008) | Datasets do núcleo |
| Ponto de operação | Escolhido no teste | Escolhido na validação (ADR 0006) | Evita vazamento (Art. 4) |
| Augmentation | Recorte, espelho e escala a cada época | **Nenhuma**: um embedding por imagem | Os embeddings são extraídos uma vez (ADR 0001). Gerar várias versões aumentadas multiplicaria o tempo de extração em CPU |
| Limites do gap | Ambíguos | Cabeça T ignora idades **a** com T + g₋ ≤ a < T + g₊ (g₋ negativo), em anos inteiros | Precisa ser definido |
| Gap das cabeças 13 e 16 (contribuição a) | Não existem no paper | 13: [−2, +2] (igual à 12); 16: [−2, +3] (igual à 15) | Mesma proporção dos vizinhos |
| Gap na avaliação | Não informado | **Não se aplica**: toda imagem de teste entra na métrica | Na operação real não dá para excluir quem está perto do limiar |
| Idades > 101 | Fora das classes | Truncadas para 101 só no alvo da cabeça de idade; o MAE usa a idade real | Pouquíssimas imagens no UTKFace |
| Faixas da Eq. 7 | Fronteiras listadas | [0,4), [4,8), …, [36,42), [42,50), [50, ∞); sorteio **com reposição**; uma época = N sorteios | Precisa ser definido |
| Peso das losses | Não informado | L = CE_idade + Σ_T BCE_T, todos com peso 1 | Escolha neutra |
| Otimização | Não informado | Adam, lr = 1e-3, batch 256, até 100 épocas, early stopping com paciência 10 na loss de validação; weight decay 0 | Adam com lr 1e-3 é o exemplo do framework de Paplhám & Franc, que o código do paper usa como base |
| Seeds | Não informado | 5 seeds (42 a 46); reporta média ± desvio-padrão | Com poucos dados, uma seed só não basta para comparar modelos |

## Alternativas consideradas

- **Seguir a descrição antiga do plano (focal + α)** — reproduziria uma configuração que o próprio paper descartou.
- **Otimizar com Optuna os hiperparâmetros que faltam** — ajustaria a reprodução aos nossos dados, mas é mais um experimento caro. Fica para o experimento 03, que já tem Optuna; a reprodução usa valores fixos.
- **Extrair embeddings aumentados (ex.: original + espelho)** — mais perto do paper, mas dobra a extração. Pode entrar depois como ablação, se sobrar tempo.

## Consequências

- O plano 000, seção 5, passa a descrever a configuração final do paper.
- O `data/README.md` registra o checkpoint `ep16`.
- O relatório compara a **direção** dos efeitos com o paper, nunca os números absolutos.
- Toda decisão marcada "Nós" acima vai para a seção de limitações do relatório.
