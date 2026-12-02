# 0007 — Obtenção dos datasets e o "um comando só"

Status: aceita · Data: 2026-11-26 · Relacionado: constituição Art. 1.1 e 2.3, data/README.md, specs/001

## Contexto

O Art. 1.1 pede que tudo suba com `docker compose up`, sem passo manual depois. Mas:

- o UTKFace é distribuído por links do Google Drive (instáveis para download automatizado) ou pelo Kaggle (exige token pessoal);
- o FG-NET não tem distribuição oficial ativa, só cópias de terceiros;
- as licenças proíbem redistribuir as imagens, então não dá para hospedar uma cópia própria;
- a DAG `bootstrap_dataset` está descrita como "manual".

## Decisão

1. **Antes** do `docker compose up`, a pessoa coloca os arquivos originais em `data/raw/` (passo único, documentado no README com links e SHA-256 esperados). Isso não contraria o Art. 1.1, que fala de passos *depois* do comando.
2. A `bootstrap_dataset` confere os SHA-256 e falha com mensagem clara se faltar algo.
3. Depois do `up`, nada é manual: `bootstrap_dataset` roda com `schedule="@once"`, as DAGs nascem despausadas e `extract_embeddings` e `train_models` são encadeadas por Assets do Airflow 3.
4. Os pesos dos modelos (FaRL, CLIP, YuNet) são baixados automaticamente, com SHA-256 conferido, porque os termos permitem e as URLs são estáveis. *(Confirmar os termos de cada um em `data/README.md`.)*

## Alternativas consideradas

- **Download automático de tudo** — cumpre o Art. 1.1 à risca, mas depende de token do Kaggle e de cópias não oficiais do FG-NET. Quebra fácil e deixa a origem dos dados obscura.
- **Manter as DAGs manuais** — mais simples, mas contraria o Art. 1.1.

## Consequências

- O primeiro `up` leva bastante tempo (extração e treino). O dashboard precisa mostrar "pipeline em andamento" enquanto não existe champion, e a API responde 503 nesse intervalo (já previsto no contrato).
- Precisa de um teste de ponta a ponta com um mini-dataset sintético, para validar o pipeline sem os dados reais.
