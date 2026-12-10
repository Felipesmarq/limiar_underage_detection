# 011 — Relatório SBC: plano

Status: **aprovada** · Spec: [`spec.md`](spec.md)

## 1. Arquivos

| Arquivo | Responsabilidade |
|---|---|
| `reports/relatorio/relatorio.md` | O texto do relatório (fonte) |
| `reports/relatorio/sbc.css` | O estilo do template SBC (R2) para impressão em A4 |
| `reports/relatorio/figuras/` | Figuras geradas para o relatório (R6) |
| `reports/relatorio/relatorio.pdf` | A entrega (R1), versionada |
| `src/limiar/report/markdown.py` | Conversor do subconjunto de Markdown para HTML |
| `src/limiar/report/build.py` | Comando: confere os `run_id`, gera o HTML e chama o Chrome para o PDF |
| `src/limiar/report/figures.py` | Figuras de resultados, lidas das tabelas de `reports/tabelas/` |
| `tests/unit/test_report.py` | Conversor, conferência dos `run_id` e regras do CSS |

## 2. Decisões

- **Markdown próprio, sem biblioteca.** Não há conversor de Markdown no ambiente, e instalar um seria uma dependência a mais só para isso. O subconjunto usado é pequeno: títulos numerados, parágrafos, negrito, itálico, código em linha, listas, tabelas com legenda, figuras com legenda, citações [Autor Ano] e um bloco de metadados no topo (título, autor, *Abstract*, Resumo). O conversor tem testes.
- **PDF pelo Chrome headless.** O Chrome instalado imprime HTML em PDF respeitando `@page` (A4 e margens). Os cabeçalhos e rodapés do próprio Chrome ficam desligados; o número da página vem do CSS. Sem LaTeX e sem LibreOffice, que não estão instalados.
- **Fontes.** `font-family: "Times New Roman", "Liberation Serif", "Nimbus Roman", serif` e o equivalente para Helvetica. As Liberation têm as mesmas métricas, então a paginação é igual à de uma máquina com as fontes originais.
- **Números só das tabelas geradas.** Os valores do texto são copiados de `reports/tabelas/`, que vêm do MLflow com o `run_id`. O build extrai todo `run_id` citado (padrão: 8 caracteres hexadecimais entre crases) e confere se ele aparece em alguma tabela.
- **Estrutura do texto** (alvo de páginas entre parênteses):
  1. Introdução: problema, paper, objetivo e contribuições (1)
  2. Dados e análise exploratória (1,5)
  3. Método: embeddings congelados, modelos, protocolos de validação, métrica e hipóteses (2)
  4. Arquitetura de MLOps (1,5)
  5. Resultados: comparação dos modelos, reprodução do paper, hipóteses e as duas rodadas (2,5)
  6. Discussão, limitações e ética (1)
  7. Conclusão (0,5)
  - Referências

## 3. Riscos

- **Tamanho.** Há material para muito mais que 10 páginas. O corte segue a regra: fica no texto o que responde às perguntas da disciplina e às hipóteses; o resto é citado pelo caminho no repositório.
- **Diferença de renderização.** O PDF é conferido visualmente página a página antes da entrega.
