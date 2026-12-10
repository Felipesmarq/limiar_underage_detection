# 008 — API de inferência: plano

Status: **aprovada** · Spec: [`spec.md`](spec.md)

## 1. Arquivos

| Arquivo | Responsabilidade |
|---|---|
| `src/limiar/api/schemas.py` | Modelos Pydantic v2 espelhando os `components.schemas` do contrato (`extra="forbid"` onde o contrato tem `additionalProperties: false`) |
| `src/limiar/api/champion.py` | `ChampionModel` (pyfunc + metadados) e `ChampionProvider` (carrega pelo alias, confere a versão periodicamente, troca de forma atômica) |
| `src/limiar/api/inference.py` | Validação do R4 e do R5 e montagem das respostas do R6 |
| `src/limiar/api/queries.py` | SQL de `/v1/predictions`, `/v1/metrics/live` e `/v1/devices` (psycopg 3) |
| `src/limiar/api/app.py` | `create_app(settings, provider)`: rotas, handlers de erro (problem+json) e a tarefa de refresh |
| `src/limiar/api/__main__.py` | `python -m limiar.api` (uvicorn) |
| `api/Dockerfile`, `api/requirements.txt` | Imagem com torch CPU, mlflow-skinny, fastapi, uvicorn e psycopg |
| `tests/unit/test_api_*.py`, `tests/db/test_api_queries.py`, `tests/integration/test_api_mlflow.py` | CA1–CA5 |

## 2. Decisões

- **Pydantic escrito à mão, conferido pelo contrato.** Gerar o código a partir do OpenAPI traria uma ferramenta a mais. Em vez disso, o teste de contrato (CA1) valida toda resposta contra o `openapi.yaml`, usando os schemas do próprio arquivo como JSON Schema 2020-12 (o OpenAPI 3.1 é compatível), com `$ref` resolvido por um `referencing.Registry`.
- **Validação do lote feita por nós.** O corpo de `/v1/predict/batch` é lido como JSON cru e validado item a item, para o 422 conseguir apontar os índices em `invalid_items` (ADR 0009). Um 422 genérico do FastAPI não diria quais itens falharam.
- **Champion injetável.** O `create_app` recebe um `provider`. Nos testes de unidade ele é falso (um modelo em memória); nos de integração, é o MLflow com SQLite e o alias de verdade.
- **Troca atômica (R3).** O novo `ChampionModel` é carregado por inteiro e só depois substitui a referência. Uma requisição em andamento termina com o modelo antigo.
- **Decisão em float32:** usa `decide()` da spec 004, a mesma regra da restrição do banco.
- **Conexões curtas ao banco,** uma por requisição de consulta. O volume é baixo (dashboard e DAG), e isso evita um pool a mais.
- **`only_minor` sem `threshold_age` = alguma cabeça "menor".** O contrato não define esse caso, e é a leitura mais útil para o dashboard. Fica registrado aqui.
- **Latência p50/p95:** `percentile_cont` no Postgres, sobre o `latency_ms` de `ml.prediction` (recebimento → predição, gravado pela spec 007).

## 3. Riscos

- **Sem champion até a spec 007:** a API sobe `degraded` e as rotas de inferência dão 503. Isso é o comportamento do contrato, não falha.
- **Tamanho da imagem:** o PyTorch CPU é necessário para rodar o MLP pelo pyfunc. O backbone não entra.
