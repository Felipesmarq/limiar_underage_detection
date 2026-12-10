# 005 — Edge simulado: plano

Status: **aprovada** · Spec: [`spec.md`](spec.md)

## 1. Arquivos

| Arquivo | Responsabilidade |
|---|---|
| `src/limiar/edge/frames.py` | Leitura do manifesto, fatias por totem (R3) e preparo do rosto nos modos `precropped` e `yunet` (R4) |
| `src/limiar/edge/payloads.py` | Montagem dos payloads de evento e de status (R6, R9). São funções puras |
| `src/limiar/edge/totem.py` | `Totem`: cliente MQTT, Last Will, status, contadores |
| `src/limiar/edge/simulator.py` | Laço principal: agendamento por totem, descarte de quadros atrasados, autoverificação, batimento, sinais |
| `src/limiar/edge/__main__.py` | `python -m limiar.edge` |
| `embedded/Dockerfile`, `embedded/requirements.txt` | Imagem com PyTorch CPU (índice CPU), open_clip, OpenCV headless, paho e jsonschema |
| `docker-compose.yml` | Serviço `edge-sim` |
| `tests/unit/test_edge_*.py`, `tests/integration/test_edge_mqtt.py` | CA1–CA5 |

## 2. Decisões

- **Agendamento num só laço.** Cada totem tem um "próximo horário". O laço escolhe o totem com o horário mais cedo, espera até ele, lê a imagem, codifica e publica pelo cliente daquele totem. O encoder é usado por um totem de cada vez, então não precisa de trava. Os clientes MQTT têm cada um a sua thread de rede (`loop_start`).
- **Descarte em vez de fila (R8).** Se o horário de um totem já passou em mais de um período, aquele quadro é contado como descartado e o horário avança. Assim, um encoder lento não acumula atraso nem estoura memória.
- **`precropped` por padrão.** As imagens do `stream` são recortes do UTKFace, iguais aos do treino. Recortar de novo mudaria a distribuição dos embeddings. Isso diverge da frase "detecta e recorta" do plan 000, cuja linha é atualizada.
- **Autoverificação com o validador do ingestor.** Usar o mesmo código dos dois lados garante que edge e ingestor concordam sobre o contrato.
- **Encoder falso nos testes.** Gera vetores normalizados e determinísticos a partir do `sample_id`. O encoder real (FaRL) entra só no CA6, no compose.
- **Volume de dados só para leitura.** Os pesos já estão em `data/models/` (spec 002) e o manifesto em `data/processed/` (spec 001). O edge-sim não baixa nada, e um peso ausente é erro.
- **Encerramento testado em processo separado.** Os testes de SIGTERM e SIGKILL rodam o simulador num processo filho, para o sinal ser real.

## 3. Custo

Com o FaRL e 2 threads, uma imagem leva ~0,3 s (spec 002: ~3,7 imagens/s com 4 threads no perfil `balanced`). Os padrões, 3 totens a 0,5 quadro/s, pedem 1,5 imagem/s, com folga. Acima da capacidade, o R8 descarta quadros e o `events_dropped` mostra isso no dashboard.
