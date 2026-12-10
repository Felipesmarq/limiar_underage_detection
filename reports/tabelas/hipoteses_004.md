# Spec 004 — hipóteses H1–H5

Dados: **reais**. Média ± desvio-padrão de 5 seeds; F2 com recall 0,99 (limiar da validação). Para m0, a decisão do paper (idade predita < τ). Uma diferença conta quando passa de um desvio-padrão combinado.

## H1 — F supera m0 em F2 nas cabeças 12 e 15: parcial (1/4)

| Conjunto | Cabeça | F | m0 | runs |
|---|---|---|---|---|
| UTKFace-teste | 12 | 0.845 ± 0.027 | 0.944 ± 0.001 | `3c95a90b` / `576cebe7` |
| UTKFace-teste | 15 | 0.958 ± 0.004 | 0.948 ± 0.011 | `3c95a90b` / `576cebe7` |
| FG-NET | 12 | 0.922 ± 0.008 | 0.910 ± 0.010 | `3c95a90b` / `576cebe7` |
| FG-NET | 15 | 0.895 ± 0.008 | 0.927 ± 0.004 | `3c95a90b` / `576cebe7` |

## H2 — MAE de F ≤ MAE de m0 + 0,3 ano: **confirmada**

| Conjunto | Cabeça | F | m0 | runs |
|---|---|---|---|---|
| UTKFace-teste | MAE | 4.579 ± 0.017 | 4.399 ± 0.023 | `3c95a90b` / `576cebe7` |
| FG-NET | MAE | 5.134 ± 0.112 | 5.263 ± 0.110 | `3c95a90b` / `576cebe7` |

## H3 — ganho de F sobre m0 em 18 e 21 < ganho em 12 e 15: **não confirmada**

| Conjunto | Cabeça | F | m0 | runs |
|---|---|---|---|---|
| UTKFace-teste | 12 | 0.845 ± 0.027 | 0.944 ± 0.001 | `3c95a90b` / `576cebe7` |
| UTKFace-teste | 15 | 0.958 ± 0.004 | 0.948 ± 0.011 | `3c95a90b` / `576cebe7` |
| UTKFace-teste | 18 | 0.706 ± 0.014 | 0.829 ± 0.006 | `3c95a90b` / `576cebe7` |
| UTKFace-teste | 21 | 0.742 ± 0.016 | 0.747 ± 0.011 | `3c95a90b` / `576cebe7` |
| FG-NET | 12 | 0.922 ± 0.008 | 0.910 ± 0.010 | `3c95a90b` / `576cebe7` |
| FG-NET | 15 | 0.895 ± 0.008 | 0.927 ± 0.004 | `3c95a90b` / `576cebe7` |
| FG-NET | 18 | 0.908 ± 0.003 | 0.939 ± 0.002 | `3c95a90b` / `576cebe7` |
| FG-NET | 21 | 0.930 ± 0.002 | 0.952 ± 0.002 | `3c95a90b` / `576cebe7` |

## H4 — F6 mantém as cabeças do paper (−0,01 no máx.; comparado a F) e supera m0 em 13 e 16: parcial (6/12)

| Conjunto | Cabeça | F6 | F / m0 | runs |
|---|---|---|---|---|
| UTKFace-teste | 12 | 0.896 ± 0.016 | 0.845 ± 0.027 | `d8eb6531` / `3c95a90b` |
| UTKFace-teste | 15 | 0.947 ± 0.007 | 0.958 ± 0.004 | `d8eb6531` / `3c95a90b` |
| UTKFace-teste | 18 | 0.706 ± 0.024 | 0.706 ± 0.014 | `d8eb6531` / `3c95a90b` |
| UTKFace-teste | 21 | 0.742 ± 0.008 | 0.742 ± 0.016 | `d8eb6531` / `3c95a90b` |
| UTKFace-teste | 13 | 0.873 ± 0.022 | 0.946 ± 0.004 | `d8eb6531` / `576cebe7` |
| UTKFace-teste | 16 | 0.675 ± 0.031 | 0.762 ± 0.027 | `d8eb6531` / `576cebe7` |
| FG-NET | 12 | 0.920 ± 0.014 | 0.922 ± 0.008 | `d8eb6531` / `3c95a90b` |
| FG-NET | 15 | 0.884 ± 0.017 | 0.895 ± 0.008 | `d8eb6531` / `3c95a90b` |
| FG-NET | 18 | 0.909 ± 0.002 | 0.908 ± 0.003 | `d8eb6531` / `3c95a90b` |
| FG-NET | 21 | 0.927 ± 0.004 | 0.930 ± 0.002 | `d8eb6531` / `3c95a90b` |
| FG-NET | 13 | 0.917 ± 0.011 | 0.916 ± 0.006 | `d8eb6531` / `576cebe7` |
| FG-NET | 16 | 0.906 ± 0.005 | 0.918 ± 0.003 | `d8eb6531` / `576cebe7` |

## H5 — FaRL supera CLIP (F × F-clip) em F2 nas 4 cabeças e em MAE: parcial (1/10)

| Conjunto | Cabeça | F | F-clip | runs |
|---|---|---|---|---|
| UTKFace-teste | 12 | 0.845 ± 0.027 | 0.950 ± 0.007 | `3c95a90b` / `3cb47448` |
| UTKFace-teste | 15 | 0.958 ± 0.004 | 0.975 ± 0.003 | `3c95a90b` / `3cb47448` |
| UTKFace-teste | 18 | 0.706 ± 0.014 | 0.798 ± 0.015 | `3c95a90b` / `3cb47448` |
| UTKFace-teste | 21 | 0.742 ± 0.016 | 0.715 ± 0.009 | `3c95a90b` / `3cb47448` |
| UTKFace-teste | MAE | 4.579 ± 0.017 | 4.189 ± 0.022 | `3c95a90b` / `3cb47448` |
| FG-NET | 12 | 0.922 ± 0.008 | 0.926 ± 0.005 | `3c95a90b` / `3cb47448` |
| FG-NET | 15 | 0.895 ± 0.008 | 0.914 ± 0.007 | `3c95a90b` / `3cb47448` |
| FG-NET | 18 | 0.908 ± 0.003 | 0.927 ± 0.004 | `3c95a90b` / `3cb47448` |
| FG-NET | 21 | 0.930 ± 0.002 | 0.939 ± 0.001 | `3c95a90b` / `3cb47448` |
| FG-NET | MAE | 5.134 ± 0.112 | 4.713 ± 0.120 | `3c95a90b` / `3cb47448` |

