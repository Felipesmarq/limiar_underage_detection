# Spec 004 — hipóteses H1–H5 (rodada 1: 20 épocas, ADR 0012; substituída pela rodada do ADR 0013)

Dados: **reais**. Média ± desvio-padrão de 5 seeds; F2 com recall 0,99 (limiar da validação). Para m0, a decisão do paper (idade predita < τ). Uma diferença conta quando passa de um desvio-padrão combinado.

## H1 — F supera m0 em F2 nas cabeças 12 e 15: parcial (3/4)

| Conjunto | Cabeça | F | m0 | runs |
|---|---|---|---|---|
| UTKFace-teste | 12 | 0.894 ± 0.009 | 0.940 ± 0.003 | `2971fa37` / `9900c282` |
| UTKFace-teste | 15 | 0.962 ± 0.003 | 0.912 ± 0.010 | `2971fa37` / `9900c282` |
| FG-NET | 12 | 0.927 ± 0.006 | 0.908 ± 0.007 | `2971fa37` / `9900c282` |
| FG-NET | 15 | 0.937 ± 0.002 | 0.920 ± 0.003 | `2971fa37` / `9900c282` |

## H2 — MAE de F ≤ MAE de m0 + 0,3 ano: parcial (1/2)

| Conjunto | Cabeça | F | m0 | runs |
|---|---|---|---|---|
| UTKFace-teste | MAE | 5.171 ± 0.027 | 4.538 ± 0.016 | `2971fa37` / `9900c282` |
| FG-NET | MAE | 4.457 ± 0.106 | 5.317 ± 0.066 | `2971fa37` / `9900c282` |

## H3 — ganho de F sobre m0 em 18 e 21 < ganho em 12 e 15: parcial (1/2)

| Conjunto | Cabeça | F | m0 | runs |
|---|---|---|---|---|
| UTKFace-teste | 12 | 0.894 ± 0.009 | 0.940 ± 0.003 | `2971fa37` / `9900c282` |
| UTKFace-teste | 15 | 0.962 ± 0.003 | 0.912 ± 0.010 | `2971fa37` / `9900c282` |
| UTKFace-teste | 18 | 0.833 ± 0.002 | 0.765 ± 0.009 | `2971fa37` / `9900c282` |
| UTKFace-teste | 21 | 0.758 ± 0.007 | 0.740 ± 0.002 | `2971fa37` / `9900c282` |
| FG-NET | 12 | 0.927 ± 0.006 | 0.908 ± 0.007 | `2971fa37` / `9900c282` |
| FG-NET | 15 | 0.937 ± 0.002 | 0.920 ± 0.003 | `2971fa37` / `9900c282` |
| FG-NET | 18 | 0.925 ± 0.001 | 0.939 ± 0.001 | `2971fa37` / `9900c282` |
| FG-NET | 21 | 0.936 ± 0.000 | 0.952 ± 0.000 | `2971fa37` / `9900c282` |

## H4 — F6 mantém as cabeças do paper (−0,01 no máx.; comparado a F) e supera m0 em 13 e 16: parcial (9/12)

| Conjunto | Cabeça | F6 | F / m0 | runs |
|---|---|---|---|---|
| UTKFace-teste | 12 | 0.875 ± 0.007 | 0.894 ± 0.009 | `5811ad5d` / `2971fa37` |
| UTKFace-teste | 15 | 0.962 ± 0.002 | 0.962 ± 0.003 | `5811ad5d` / `2971fa37` |
| UTKFace-teste | 18 | 0.826 ± 0.009 | 0.833 ± 0.002 | `5811ad5d` / `2971fa37` |
| UTKFace-teste | 21 | 0.765 ± 0.007 | 0.758 ± 0.007 | `5811ad5d` / `2971fa37` |
| UTKFace-teste | 13 | 0.926 ± 0.002 | 0.944 ± 0.002 | `5811ad5d` / `9900c282` |
| UTKFace-teste | 16 | 0.759 ± 0.012 | 0.730 ± 0.007 | `5811ad5d` / `9900c282` |
| FG-NET | 12 | 0.924 ± 0.004 | 0.927 ± 0.006 | `5811ad5d` / `2971fa37` |
| FG-NET | 15 | 0.939 ± 0.002 | 0.937 ± 0.002 | `5811ad5d` / `2971fa37` |
| FG-NET | 18 | 0.924 ± 0.002 | 0.925 ± 0.001 | `5811ad5d` / `2971fa37` |
| FG-NET | 21 | 0.935 ± 0.001 | 0.936 ± 0.000 | `5811ad5d` / `2971fa37` |
| FG-NET | 13 | 0.941 ± 0.004 | 0.918 ± 0.006 | `5811ad5d` / `9900c282` |
| FG-NET | 16 | 0.907 ± 0.001 | 0.919 ± 0.001 | `5811ad5d` / `9900c282` |

## H5 — FaRL supera CLIP (F × F-clip) em F2 nas 4 cabeças e em MAE: parcial (1/10)

| Conjunto | Cabeça | F | F-clip | runs |
|---|---|---|---|---|
| UTKFace-teste | 12 | 0.894 ± 0.009 | 0.958 ± 0.006 | `2971fa37` / `90cf8b7c` |
| UTKFace-teste | 15 | 0.962 ± 0.003 | 0.972 ± 0.000 | `2971fa37` / `90cf8b7c` |
| UTKFace-teste | 18 | 0.833 ± 0.002 | 0.898 ± 0.009 | `2971fa37` / `90cf8b7c` |
| UTKFace-teste | 21 | 0.758 ± 0.007 | 0.812 ± 0.007 | `2971fa37` / `90cf8b7c` |
| UTKFace-teste | MAE | 5.171 ± 0.027 | 4.909 ± 0.059 | `2971fa37` / `90cf8b7c` |
| FG-NET | 12 | 0.927 ± 0.006 | 0.944 ± 0.002 | `2971fa37` / `90cf8b7c` |
| FG-NET | 15 | 0.937 ± 0.002 | 0.922 ± 0.002 | `2971fa37` / `90cf8b7c` |
| FG-NET | 18 | 0.925 ± 0.001 | 0.935 ± 0.002 | `2971fa37` / `90cf8b7c` |
| FG-NET | 21 | 0.936 ± 0.000 | 0.954 ± 0.002 | `2971fa37` / `90cf8b7c` |
| FG-NET | MAE | 4.457 ± 0.106 | 4.299 ± 0.135 | `2971fa37` / `90cf8b7c` |

