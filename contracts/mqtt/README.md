# Contrato MQTT — v1

Broker: `mosquitto:1883` dentro da rede do compose. Exposto como `localhost:1883` no host só para depuração.

## Tópicos

| Tópico | Quem publica | QoS | Retained | Payload |
|---|---|---|---|---|
| `limiar/v1/devices/{device_id}/embeddings` | `edge-sim` | 1 | não | [`embedding_event.schema.json`](embedding_event.schema.json) |
| `limiar/v1/devices/{device_id}/status` | `edge-sim` (e o broker, via LWT) | 1 | **sim** | [`device_status.schema.json`](device_status.schema.json) |

O `ingestor` assina `limiar/v1/devices/+/embeddings` e `limiar/v1/devices/+/status`.

- `device_id` segue o padrão `totem-<nome>`, por exemplo `totem-01` ou `totem-shopping-recife`.
- Cada totem configura uma **Last Will** em `.../status` com `status: "offline"` e `retained: true`. Assim, quando o container cai, o dashboard vê o totem offline.
- Ao conectar, o totem publica `status: "online"` (retained) e depois um heartbeat a cada 30 s.
- A Last Will é montada no momento da conexão, então o `sent_at` dela é o horário da conexão, não o da queda. Para saber quando o totem caiu, use o `received_at` gravado pelo ingestor.
- A Last Will só dispara em queda abrupta. No desligamento normal (SIGTERM do `docker compose stop`), o totem publica `status: "offline"` (retained) antes de desconectar.
- Os N totens rodam **num único processo** do `edge-sim`, com um modelo carregado e compartilhado e **um cliente MQTT por totem** (cada um com sua Last Will). Um container por totem estouraria o orçamento de memória (constituição, Art. 1.4).

## Regras que o ingestor aplica

Além do JSON Schema, o ingestor verifica regras que o schema não consegue expressar:

1. O `device_id` do tópico é igual ao `device_id` do payload.
2. `len(embedding) == embedding_dim`.
3. O embedding está L2-normalizado: `| ‖embedding‖₂ − 1 | < 1e-3`.
4. `event_id` repetido é descartado em silêncio. Com QoS 1 o broker pode reentregar a mesma mensagem, então a ingestão é idempotente.
5. Nenhum valor do embedding é `NaN` ou `±Infinity`. O `json` do Python aceita esses literais por padrão (fora do padrão JSON) e o tipo `number` do schema os deixa passar.

Mensagens que falham em qualquer regra vão para `raw.rejected_message` com o motivo. Elas não derrubam o ingestor e aparecem no dashboard como taxa de rejeição.

### Armadilhas de implementação

- **`format` não é validado por padrão.** O `jsonschema` em Python ignora `format: uuid` e `format: date-time` se o validador não receber um `format_checker`. Use `Draft202012Validator(schema, format_checker=Draft202012Validator.FORMAT_CHECKER)` e instale `rfc3339-validator`. Sem esse pacote, `date-time` continua passando sem checagem e sem nenhum aviso. Os testes de contrato precisam incluir um timestamp inválido para pegar isso.
- **`NaN` no parse.** Faça o parse com `json.loads(payload, parse_constant=...)` levantando erro, e registre a rejeição com motivo `schema`.
- **QoS 1 exige sessão persistente.** O ingestor conecta com `client_id` fixo, `clean_start=False` e `session_expiry_interval` maior que zero (MQTT 5), e o Mosquitto roda com `persistence true`. Sem isso, as mensagens publicadas enquanto o ingestor reinicia se perdem.
- **Status retained volta a cada reconexão.** O ingestor recebe de novo o último status de cada totem toda vez que conecta. A tabela `raw.device_status` tem `UNIQUE (device_id, sent_at, status)` e o insert usa `ON CONFLICT DO NOTHING`.
- **Device antes de tudo.** Um embedding pode chegar antes do primeiro status do totem. O ingestor faz upsert em `raw.device` em toda mensagem, porque as outras tabelas têm chave estrangeira para ela.

## Privacidade (Artigo 2 da constituição)

O payload **não tem** campo de imagem, recorte ou URL de imagem. Como `additionalProperties: false`, o ingestor rejeita qualquer tentativa de incluir um.

O bloco `evaluation_label` existe só porque o edge é simulado: ele carrega a idade real da imagem do split `stream` para o dashboard calcular recall e taxa de falso adulto ao vivo. Num sistema real esse bloco não existiria.

## Versionamento

`schema_version` segue `MAJOR.MINOR`. Campo novo opcional incrementa o MINOR. Remover ou renomear campo, ou mudar tipo, incrementa o MAJOR **e** o prefixo do tópico (`limiar/v2/...`).
