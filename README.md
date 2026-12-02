# Limiar

Estimativa facial de idade e detecção de menoridade com pipeline completo de MLOps, rodando localmente em CPU.

Projeto individual da disciplina de Aprendizado de Máquina (CESAR School, unidade 2). Releitura de *"Underage Detection through a Multi-Task and MultiAge Approach for Screening Minors in Unconstrained Imagery"* (Gaul et al., 2025).

> Experimento acadêmico, não um produto de verificação de idade. Ver `specs/constitution.md`, Art. 2.5.

## Status

Fase de especificação. Ainda não há código: pela constituição (Art. 9), cada componente segue spec → plan → tasks → código.

## Onde está cada coisa

| Pasta | Conteúdo |
|---|---|
| `specs/` | `constitution.md` (regras que valem para tudo) e uma pasta `NNN-nome/` por componente |
| `contracts/` | Fonte da verdade entre componentes: `mqtt/`, `db/`, `api/`. Mudanças em `contracts/CHANGELOG.md` |
| `docs/adr/` | Decisões arquiteturais |
| `data/` | Só o `README.md` (origem e licença dos datasets). Os dados ficam fora do git |
| `notebooks/` | EDA e análise dos experimentos (só leem dados já preparados) |
| `src/limiar/` | Código compartilhado: features, modelos, avaliação |
| `embedded/` | `edge-sim`, o simulador de totens |
| `ingestor/` | Ingestor MQTT → Postgres |
| `dags/` | DAGs do Airflow |
| `api/` | API de inferência (FastAPI) |
| `app/` | Dashboard (Streamlit) |
| `mlruns/` | Artefatos do MLflow (volume, fora do git) |
| `reports/` | Relatório no template SBC |

## Como rodar

Será definido na spec `010-conteinerizacao`. O alvo é um único `docker compose up` (constituição, Art. 1).
