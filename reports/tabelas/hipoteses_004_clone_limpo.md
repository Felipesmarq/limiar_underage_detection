<!-- Cópia da tabela gerada pelo pipeline no clone limpo da spec 010, T16 (2026-12-10, commit 50c8062), a partir do MLflow do clone. Mesma regra e mesmo código de reports/tabelas/hipoteses_004.md; os run_id são os do MLflow do clone. -->
# Spec 004 — hipóteses H1–H5

Dados: **reais**. Média ± desvio-padrão de 5 seeds; F2 com recall 0,99 (limiar da validação). Para m0, a decisão do paper (idade predita < τ). Uma diferença conta quando passa de um desvio-padrão combinado.

## H1 — F supera m0 em F2 nas cabeças 12 e 15: **não confirmada**

| Conjunto | Cabeça | F | m0 | runs |
|---|---|---|---|---|
| UTKFace-teste | 12 | 0.851 ± 0.017 | 0.949 ± 0.006 | `df955fa2` / `eb82ff66` |
| UTKFace-teste | 15 | 0.957 ± 0.004 | 0.948 ± 0.009 | `df955fa2` / `eb82ff66` |
| FG-NET | 12 | 0.920 ± 0.006 | 0.918 ± 0.017 | `df955fa2` / `eb82ff66` |
| FG-NET | 15 | 0.897 ± 0.006 | 0.926 ± 0.004 | `df955fa2` / `eb82ff66` |

## H2 — MAE de F ≤ MAE de m0 + 0,3 ano: **confirmada**

| Conjunto | Cabeça | F | m0 | runs |
|---|---|---|---|---|
| UTKFace-teste | MAE | 4.578 ± 0.013 | 4.394 ± 0.014 | `df955fa2` / `eb82ff66` |
| FG-NET | MAE | 5.110 ± 0.095 | 5.277 ± 0.043 | `df955fa2` / `eb82ff66` |

## H3 — ganho de F sobre m0 em 18 e 21 < ganho em 12 e 15: **não confirmada**

| Conjunto | Cabeça | F | m0 | runs |
|---|---|---|---|---|
| UTKFace-teste | 12 | 0.851 ± 0.017 | 0.949 ± 0.006 | `df955fa2` / `eb82ff66` |
| UTKFace-teste | 15 | 0.957 ± 0.004 | 0.948 ± 0.009 | `df955fa2` / `eb82ff66` |
| UTKFace-teste | 18 | 0.711 ± 0.017 | 0.831 ± 0.006 | `df955fa2` / `eb82ff66` |
| UTKFace-teste | 21 | 0.750 ± 0.010 | 0.746 ± 0.007 | `df955fa2` / `eb82ff66` |
| FG-NET | 12 | 0.920 ± 0.006 | 0.918 ± 0.017 | `df955fa2` / `eb82ff66` |
| FG-NET | 15 | 0.897 ± 0.006 | 0.926 ± 0.004 | `df955fa2` / `eb82ff66` |
| FG-NET | 18 | 0.906 ± 0.002 | 0.938 ± 0.001 | `df955fa2` / `eb82ff66` |
| FG-NET | 21 | 0.930 ± 0.003 | 0.952 ± 0.000 | `df955fa2` / `eb82ff66` |

## H4 — F6 mantém as cabeças do paper (−0,01 no máx.; comparado a F) e supera m0 em 13 e 16: parcial (8/12)

| Conjunto | Cabeça | F6 | F / m0 | runs |
|---|---|---|---|---|
| UTKFace-teste | 12 | 0.879 ± 0.016 | 0.851 ± 0.017 | `7c8fd5a0` / `df955fa2` |
| UTKFace-teste | 15 | 0.950 ± 0.004 | 0.957 ± 0.004 | `7c8fd5a0` / `df955fa2` |
| UTKFace-teste | 18 | 0.711 ± 0.019 | 0.711 ± 0.017 | `7c8fd5a0` / `df955fa2` |
| UTKFace-teste | 21 | 0.750 ± 0.016 | 0.750 ± 0.010 | `7c8fd5a0` / `df955fa2` |
| UTKFace-teste | 13 | 0.883 ± 0.017 | 0.947 ± 0.003 | `7c8fd5a0` / `eb82ff66` |
| UTKFace-teste | 16 | 0.681 ± 0.024 | 0.765 ± 0.026 | `7c8fd5a0` / `eb82ff66` |
| FG-NET | 12 | 0.922 ± 0.011 | 0.920 ± 0.006 | `7c8fd5a0` / `df955fa2` |
| FG-NET | 15 | 0.887 ± 0.012 | 0.897 ± 0.006 | `7c8fd5a0` / `df955fa2` |
| FG-NET | 18 | 0.909 ± 0.003 | 0.906 ± 0.002 | `7c8fd5a0` / `df955fa2` |
| FG-NET | 21 | 0.927 ± 0.004 | 0.930 ± 0.003 | `7c8fd5a0` / `df955fa2` |
| FG-NET | 13 | 0.918 ± 0.011 | 0.916 ± 0.006 | `7c8fd5a0` / `eb82ff66` |
| FG-NET | 16 | 0.906 ± 0.003 | 0.918 ± 0.002 | `7c8fd5a0` / `eb82ff66` |

## H5 — FaRL supera CLIP (F × F-clip) em F2 nas 4 cabeças e em MAE: parcial (1/10)

| Conjunto | Cabeça | F | F-clip | runs |
|---|---|---|---|---|
| UTKFace-teste | 12 | 0.851 ± 0.017 | 0.949 ± 0.004 | `df955fa2` / `a3c68fa9` |
| UTKFace-teste | 15 | 0.957 ± 0.004 | 0.975 ± 0.002 | `df955fa2` / `a3c68fa9` |
| UTKFace-teste | 18 | 0.711 ± 0.017 | 0.788 ± 0.015 | `df955fa2` / `a3c68fa9` |
| UTKFace-teste | 21 | 0.750 ± 0.010 | 0.710 ± 0.009 | `df955fa2` / `a3c68fa9` |
| UTKFace-teste | MAE | 4.578 ± 0.013 | 4.179 ± 0.025 | `df955fa2` / `a3c68fa9` |
| FG-NET | 12 | 0.920 ± 0.006 | 0.925 ± 0.005 | `df955fa2` / `a3c68fa9` |
| FG-NET | 15 | 0.897 ± 0.006 | 0.914 ± 0.003 | `df955fa2` / `a3c68fa9` |
| FG-NET | 18 | 0.906 ± 0.002 | 0.926 ± 0.003 | `df955fa2` / `a3c68fa9` |
| FG-NET | 21 | 0.930 ± 0.003 | 0.939 ± 0.002 | `df955fa2` / `a3c68fa9` |
| FG-NET | MAE | 5.110 ± 0.095 | 4.755 ± 0.176 | `df955fa2` / `a3c68fa9` |

