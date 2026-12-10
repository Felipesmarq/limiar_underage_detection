# 009 — Dashboard (Streamlit)

Status: **concluída** · Depende de: 008 (API), relatórios das specs 001, 003 e 004 (`reports/`), constituição Art. 2 e 2.5 · Fecha a Fase B da spec 010 (T15)

## 1. Por quê

É a vitrine do projeto. Mostra ao vivo o que o pipeline faz (totens, eventos, predições e qualidade em tempo real sobre os eventos rotulados da simulação) e reúne os resultados dos experimentos para a apresentação. Não mostra rostos (Art. 2) e deixa claro que é um experimento acadêmico (Art. 2.5).

## 2. Histórias

- **H1 — Demonstração ao vivo.** Abro o dashboard e vejo:
  - os totens online e offline;
  - quantos eventos chegam por minuto;
  - a latência do recebimento à predição;
  - por cabeça de menoridade, o recall e a taxa de falso adulto do modelo champion, atualizados sozinhos.
- **H2 — Apresentação dos resultados.** Numa segunda página, vejo as figuras da EDA e as tabelas comparativas das specs 003 e 004 (as duas rodadas), cada número com o seu `run_id`.
- **H3 — Contexto ético.** Uma página explica o que o sistema é e o que não é, e os limites do uso de estimativa facial de idade em menores.

## 3. Requisitos

### Fonte dos dados

- **R1 — Só a API.** O dashboard lê **apenas a API** da spec 008 (`/v1/health`, `/v1/model`, `/v1/metrics/live`, `/v1/predictions` e `/v1/devices`) para os dados ao vivo, e **apenas arquivos de `reports/`** para os resultados. Não acessa o banco nem o MLflow direto: o contrato da API é a fronteira (Art. 3).
- **R2 — Falha da API.** Se a API estiver fora do ar, o dashboard mostra um aviso e continua navegável (a página de resultados não depende da API).

### Página "Ao vivo"

- **R3 — Estado.** Faixa com a saúde da API (`ok` ou `degraded`), o banco e o modelo champion (nome, versão e backbone), ou o aviso "sem champion".
- **R4 — Indicadores** da janela escolhida (15, 60 ou 240 min): eventos por minuto, eventos aceitos, taxa de rejeição (rejeitados ÷ recebidos), latência p50/p95 e MAE sobre os eventos rotulados.
- **R5 — Qualidade por cabeça.**
  - Tabela com n de menores e de adultos, recall, taxa de falso adulto, precisão e F2.
  - Gráfico de barras da taxa de falso adulto por cabeça, com a linha de referência de 1% (ADR 0006).
  - Métricas sem dados aparecem como "—".
- **R6 — Fluxo.** Gráfico de linha das predições por minuto, montado a partir de `/v1/predictions` (até 1.000 mais recentes).
- **R7 — Totens.** Tabela com o estado de cada totem (texto e ícone, nunca só cor), o último evento e os eventos na janela.
- **R8 — Atualização automática** a cada 10 s, só na parte ao vivo (`st.fragment(run_every=...)`).

### Página "Resultados"

- **R9.** As figuras de `reports/figuras/eda/` e as tabelas de `reports/tabelas/` (comparação 003 e hipóteses 004, as duas rodadas), renderizadas. Um arquivo ausente vira uma nota, não um erro.

### Página "Sobre"

- **R10.** Texto curto sobre:
  - o objetivo acadêmico e a releitura de Gaul et al. (2025);
  - a privacidade (o edge publica só embeddings);
  - o fato de que a idade real só existe na simulação;
  - os limites éticos (Art. 2.5).

### Operação

- **R11 — Configuração** por `LIMIAR_API_URL` (padrão `http://api:8000`) e `LIMIAR_REPORTS_DIR` (padrão `<repo>/reports`).
- **R12 — Compose (spec 010, T15).**
  - imagem própria, sem PyTorch;
  - porta `127.0.0.1:${LIMIAR_DASHBOARD_PORT:-8501}`;
  - `reports/` montado só para leitura;
  - `mem_limit: 512m`;
  - healthcheck em `/_stcore/health`;
  - depende da `api` saudável.

## 4. Critérios de aceite

| ID | Critério |
|---|---|
| CA1 | As transformações (taxa de rejeição, série por minuto, tabela de cabeças e de totens) têm testes de unidade com respostas da API montadas à mão |
| CA2 | Com `streamlit.testing.v1.AppTest` e uma API falsa, as três páginas rodam sem exceção. Com a API fora do ar, a página ao vivo mostra o aviso e as outras funcionam |
| CA3 | Nenhuma imagem de rosto é lida ou exibida: as únicas imagens vêm de `reports/figuras/eda/`, que só tem gráficos (spec 001, R17) |
| CA4 | No compose, `dashboard` fica `healthy` e a página carrega com dados reais da API |
