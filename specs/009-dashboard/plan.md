# 009 — Dashboard: plano

Status: **aprovada** · Spec: [`spec.md`](spec.md)

## 1. Arquivos

| Arquivo | Responsabilidade |
|---|---|
| `src/limiar/dashboard/client.py` | Cliente da API (GET com timeout curto). Erros viram `ApiUnavailable` |
| `src/limiar/dashboard/views.py` | Transformações puras: respostas da API → DataFrames e indicadores (testáveis sem Streamlit) |
| `src/limiar/dashboard/charts.py` | Gráficos Altair (barras de falso adulto com a linha de 1%; linha de predições por minuto) |
| `src/limiar/dashboard/app.py` | O app Streamlit (`st.navigation` com as páginas Ao vivo, Resultados e Sobre) |
| `dashboard/Dockerfile`, `dashboard/requirements.txt` | Imagem com streamlit, altair e pandas |
| `tests/unit/test_dashboard_views.py`, `tests/unit/test_dashboard_app.py` | CA1–CA3 |

## 2. Decisões

- **Uma fonte, a API (R1).** Mantém o dashboard desacoplado do banco: o contrato da API é testado na spec 008, e o dashboard herda essa garantia.
- **Forma de cada dado** (diretrizes de visualização do projeto):
  - indicadores como números de destaque (`st.metric`), não como gráficos;
  - taxa de falso adulto por cabeça em barras, uma série e uma cor, com a linha de referência de 1% e tooltip;
  - predições por minuto numa linha de 2 px, com tooltip;
  - toda informação de um gráfico também numa tabela;
  - estado dos totens em texto com ícone (🟢 online, 🔴 offline, ⚪ desconhecido), nunca só cor.
- **Cor:** a série única usa o azul do esquema de referência (`#2a78d6`); a linha de referência é cinza tracejada. Nenhum gráfico tem duas escalas.
- **Atualização automática** com `st.fragment(run_every="10s")`, só na parte ao vivo, para não reler a página inteira.
- **Testes com `AppTest`:** o app aceita um cliente injetado em `st.session_state["api"]` (falso nos testes), e o `AppTest` roda o script sem navegador.
