# 011 — Relatório no formato SBC

Status: **aprovada** · Depende de: todas as specs (001–010), constituição Art. 2.5, 5.2, 6.3 e 9.3, ADRs 0001–0013 · Template: `sbc_template.docx` (modelo oficial de artigos da SBC, fornecido pelo autor)

## 1. Por quê

O relatório é a entrega escrita da disciplina. Ele precisa contar, de forma curta e verificável, o que foi feito, o que deu certo e o que não deu, com cada número ligado ao run do MLflow que o produziu (Art. 6.3). Várias specs e ADRs deixaram itens que "vão para o relatório"; esta spec junta todos num lugar só.

## 2. Histórias

- **H1 — Professor.** Abro um PDF curto, no formato SBC, e entendo o problema, o método, os resultados, a arquitetura de MLOps e os limites éticos sem precisar abrir o repositório.
- **H2 — Autor.** Quando eu corrigir uma frase ou um número, regenero o PDF com um comando, sem formatar nada à mão.
- **H3 — Avaliador.** Qualquer número de resultado do texto tem um `run_id` que eu acho no MLflow ou nas tabelas de `reports/tabelas/`.

## 3. Requisitos

### Formato

- **R1 — Só o PDF é a entrega.** Um arquivo `reports/relatorio/relatorio.pdf`, em português, com *Abstract* e Resumo.
- **R2 — Estilo do template SBC:**
  - página A4, uma coluna, margens de 3,5 cm em cima, 2,5 cm embaixo e 3 cm dos lados;
  - texto em Times 12, justificado; o primeiro parágrafo de cada seção sem recuo, os seguintes com recuo de 1,27 cm;
  - título em 16 pt, negrito, centralizado; autor, instituição e e-mail centralizados;
  - *Abstract* e Resumo em Times 12, com recuo de 0,8 cm dos dois lados e a palavra inicial em negrito;
  - títulos de seção em 13 pt, negrito, alinhados à esquerda e numerados; subseções em 12 pt, negrito;
  - legendas de figuras e tabelas em Helvetica 10, negrito, centralizadas (justificadas com recuo de 0,8 cm se passarem de uma linha); legenda da tabela acima dela, da figura abaixo;
  - tabelas sem fundo colorido e sem linhas grossas; números com as casas decimais que a precisão justifica;
  - referências em 12 pt, citadas como [Autor Ano], com a primeira linha sem recuo e as seguintes com recuo de 0,5 cm.

  Times e Helvetica entram pelas equivalentes métricas instaladas no sistema (Liberation Serif/Nimbus Roman e Liberation Sans/Nimbus Sans).
- **R3 — Autoria.** Felipe Santos Marques Filho, CESAR School, fsmf@cesar.school.
- **R4 — Conciso.** A disciplina não fixa limite de páginas. O alvo é de 8 a 10 páginas de texto, mais as referências. Detalhes que não cabem ficam no repositório e são citados pelo caminho (specs, ADRs, diário).

### Produção

- **R5 — Fonte em texto, PDF gerado.** O texto fica em `reports/relatorio/relatorio.md`, num subconjunto simples de Markdown. Um comando, `python -m limiar.report.build`, gera o HTML com o estilo do R2 e o PDF pelo Google Chrome em modo headless. Nenhuma dependência nova é instalada.
- **R6 — Figuras por código.** As figuras novas (resultados e arquitetura) saem de scripts que leem só `reports/` e os arquivos versionados. Nenhum número novo nasce numa figura.

### Conteúdo

- **R7 — Rastreabilidade (Art. 6.3).** Todo número de resultado tem o `run_id` (os 8 primeiros caracteres) na própria tabela ou na nota dela. O build falha se o texto citar um `run_id` que não aparece em `reports/tabelas/`.
- **R8 — MLP multitarefa como o MLP da lista.** Decisão do autor (2026-12-10): o MLP multitarefa do paper é o MLP da lista de modelos comparados exigida pela disciplina. Ele entra na comparação com o baseline e os modelos clássicos, nas mesmas tarefas e métricas (MAE da idade e F2@18 com recall 0,99, limiar escolhido na validação). O MLP raso do scikit-learn, que também foi rodado na spec 003, aparece como referência, porque nenhum resultado medido é omitido.
- **R9 — Itens obrigatórios,** vindos da constituição e dos ADRs:

  | Item | Origem |
  |---|---|
  | Limites éticos da estimativa facial de idade em menores, incluindo a motivação declarada no paper | Art. 2.5 |
  | O UTKFace não identifica pessoas: pode haver a mesma pessoa em splits diferentes | Art. 5.2; spec 001 |
  | Sem a limpeza de rótulos que o paper fez (~3 mil imagens) | spec 001 |
  | Número de positivos de cada cabeça na validação (limiares instáveis nas cabeças raras) | ADR 0006 |
  | Prevalência de cada cabeça no FG-NET, junto com as métricas | ADR 0008 |
  | O teto de qualidade fica preso aos embeddings congelados | ADR 0001 |
  | Embeddings não são anônimos: ainda carregam informação de identidade | ADR 0002 |
  | Comparar a **direção** dos efeitos com o paper, não os números absolutos; listar as adaptações | ADR 0011 |
  | As duas rodadas de treino (20 e até 300 épocas) lado a lado, com o motivo da mudança | ADR 0013 |
  | Justificativas das decisões a partir dos ADRs | Art. 9.3 |
  | Diferenças numéricas entre execuções (clone limpo × desenvolvimento) e o efeito nas hipóteses | spec 010, T16 |

- **R10 — O split `stream` não entra em nenhuma avaliação.** As métricas ao vivo da simulação aparecem só como demonstração do sistema.

## 4. Critérios de aceite

| ID | Critério |
|---|---|
| CA1 | `python -m limiar.report.build` gera `relatorio.pdf` sem erro, em A4, a partir de um clone com `reports/` versionado |
| CA2 | O PDF segue o R2 (conferido visualmente página a página e pelas regras do CSS, testadas) |
| CA3 | Todo `run_id` citado existe em `reports/tabelas/` (teste automático) |
| CA4 | Cada item da tabela do R9 está no texto (lista conferida na revisão final, com a seção de cada um) |
| CA5 | O corpo, sem referências, tem no máximo 10 páginas |

## 5. Fora do escopo

- Versão em `.docx` ou LaTeX.
- Rodar experimentos novos. O relatório usa só os resultados já registrados (rodada 2 como oficial; rodada 1 como comparação).
