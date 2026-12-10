#!/usr/bin/env bash
# Teste de ponta a ponta da spec 010 num clone limpo (CA-B1 e CA-B2; tarefa T16).
#
# Uso:
#   scripts/smoke/010_clone_limpo.sh
#
# O que faz:
#   1. clona o repositório numa pasta nova (CLONE_DIR) e copia para lá só os dois datasets de data/raw/;
#   2. constrói as imagens e roda `docker compose up -d`, sem nenhum passo depois (ADR 0007);
#   3. amostra a memória de todos os containers a cada 15 s e acompanha o progresso a cada minuto;
#   4. termina quando a API serve um champion e o dashboard já tem predições, ou quando passa o limite;
#   5. grava um resumo com os tempos de cada DAG e o pico de memória em CLONE_DIR/clone_limpo/.
#
# Leva horas: a extração dos embeddings e o treino rodam do zero, em CPU.
#
# Variáveis (todas opcionais):
#   CLONE_DIR       pasta do clone, que não pode existir   (padrão: ~/limiar-clone-limpo)
#   CLONE_ORIGEM    de onde clonar                         (padrão: o remote origin deste repositório)
#   CLONE_REF       branch                                 (padrão: main)
#   CLONE_RAW       pasta com UTKFace.tar.gz e FGNET.zip   (padrão: data/raw/ deste repositório)
#   CLONE_MODELOS   pasta com os pesos já baixados; vazia = o pipeline baixa (padrão: vazia)
#   CLONE_PROJECT   nome do projeto compose                (padrão: limiar-clone)
#   CLONE_TIMEOUT_H limite em horas                        (padrão: 12)
#
# Isolamento: projeto compose próprio (volumes e rede próprios), portas 2xxxx no 127.0.0.1 e .env
# ignorado. As portas vão por variável de ambiente, não por .env, então o CA-A11 continua valendo.
# Outro compose do Limiar no ar falsearia a medição de memória: o script recusa começar nesse caso.
# No fim, o compose do clone fica no ar para inspeção; o script imprime como removê-lo.
set -euo pipefail

RAIZ="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

DESTINO="${CLONE_DIR:-$HOME/limiar-clone-limpo}"
ORIGEM="${CLONE_ORIGEM:-$(git -C "$RAIZ" remote get-url origin)}"
REF="${CLONE_REF:-main}"
RAW="${CLONE_RAW:-$RAIZ/data/raw}"
MODELOS="${CLONE_MODELOS:-}"
PROJETO="${CLONE_PROJECT:-limiar-clone}"
LIMITE_S=$(( ${CLONE_TIMEOUT_H:-12} * 3600 ))

while IFS= read -r var; do unset "$var"; done < <(compgen -e | grep '^LIMIAR_' || true)
export LIMIAR_PG_PORT=25432 LIMIAR_MQTT_PORT=21883 LIMIAR_MLFLOW_PORT=25000
export LIMIAR_API_PORT=28000 LIMIAR_DASHBOARD_PORT=28501 LIMIAR_AIRFLOW_PORT=28080
export LIMIAR_UID="$(id -u)" LIMIAR_GID="$(id -g)"

falha() { echo "FALHOU: $*" >&2; exit 1; }
agora() { date +%s; }
hms() { printf '%dh%02dm' $(( $1 / 3600 )) $(( $1 % 3600 / 60 )); }

[ ! -e "$DESTINO" ] || falha "$DESTINO já existe; apague ou use outro CLONE_DIR"
[ -f "$RAW/UTKFace.tar.gz" ] && [ -f "$RAW/FGNET.zip" ] || falha "faltam UTKFace.tar.gz ou FGNET.zip em $RAW"
outros=$(docker ps --format '{{.Label "com.docker.compose.project"}}' | grep -E '^limiar' | sort -u || true)
[ -z "$outros" ] || falha "há compose do Limiar no ar ($outros); pare antes (ex.: docker compose stop)"

echo "== clone de $ORIGEM ($REF) em $DESTINO"
git clone --quiet --branch "$REF" "$ORIGEM" "$DESTINO"
COMMIT=$(git -C "$DESTINO" rev-parse --short HEAD)
mkdir -p "$DESTINO/data/raw"
cp "$RAW/UTKFace.tar.gz" "$RAW/FGNET.zip" "$DESTINO/data/raw/"
if [ -n "$MODELOS" ]; then
    mkdir -p "$DESTINO/data/models"
    cp "$MODELOS"/* "$DESTINO/data/models/"
    echo "   pesos copiados de $MODELOS (o hash é conferido do mesmo jeito)"
fi
RES="$DESTINO/clone_limpo"
mkdir -p "$RES"
: > "$RES/empty.env"
echo "   commit $COMMIT; arquivos em data/: $(cd "$DESTINO/data" && find . -type f | sort | tr '\n' ' ')"

cd "$DESTINO"
dc() { docker compose -p "$PROJETO" --env-file "$RES/empty.env" "$@"; }
psql_db() { dc exec -T postgres psql -X -q -At -U limiar -d "$1" -c "$2"; }

echo "== build das imagens"
t=$(agora); dc build >"$RES/build.log" 2>&1 || { tail -n 30 "$RES/build.log" >&2; falha "build"; }
BUILD_S=$(( $(agora) - t )); echo "   $(hms $BUILD_S) (com o cache de build desta máquina)"

echo "== docker compose up -d"
T0=$(agora)
dc up -d >"$RES/up.log" 2>&1 || { cat "$RES/up.log" >&2; falha "up -d"; }
echo "$T0" > "$RES/t0"

# Amostrador de memória: "epoch container MiB", a cada 15 s, até o arquivo de controle sumir.
touch "$RES/amostrando"
(
    while [ -f "$RES/amostrando" ]; do
        ts=$(agora)
        ids=$(docker ps -q --filter "label=com.docker.compose.project=$PROJETO")
        if [ -n "$ids" ]; then
            docker stats --no-stream --format '{{.Name}} {{.MemUsage}}' $ids 2>/dev/null | LC_ALL=C awk -v ts="$ts" '
                { split($2, a, /[A-Za-z]+/); v = a[1]; u = $2; gsub(/[0-9.]/, "", u)
                  m = (u == "GiB") ? v * 1024 : (u == "MiB") ? v : (u == "KiB") ? v / 1024 : v / 1048576
                  printf "%s %s %.1f\n", ts, $1, m }' >> "$RES/memoria.txt" || true
        fi
        sleep 15
    done
) &
AMOSTRADOR=$!
parar_amostrador() { rm -f "$RES/amostrando"; wait "$AMOSTRADOR" 2>/dev/null || true; }
trap parar_amostrador EXIT

echo "== acompanhando (limite $(hms $LIMITE_S)); progresso em $RES/progresso.csv"
echo "segundos,bootstrap_sample,emb_farl,emb_clip,champion_http,predicoes,dag_runs_falhos" > "$RES/progresso.csv"
ultimo_print=0
while :; do
    sleep 60
    dt=$(( $(agora) - T0 ))
    contagens=$(psql_db limiar "SELECT (SELECT count(*) FROM ml.bootstrap_sample) || ',' ||
        (SELECT count(*) FROM ml.bootstrap_embedding WHERE backbone = 'farl-vit-b16') || ',' ||
        (SELECT count(*) FROM ml.bootstrap_embedding WHERE backbone = 'clip-vit-b16')" 2>/dev/null || echo ",,")
    pred=$(psql_db limiar "SELECT count(*) FROM ml.prediction" 2>/dev/null || echo "")
    falhos=$(psql_db airflow "SELECT count(*) FROM dag_run WHERE state = 'failed'" 2>/dev/null || echo "")
    champ=$(dc exec -T api python -c "
import urllib.request, urllib.error
try: print(urllib.request.urlopen('http://localhost:8000/v1/model', timeout=5).status)
except urllib.error.HTTPError as e: print(e.code)
except Exception: print(0)" 2>/dev/null || echo 0)
    echo "$dt,$contagens,$champ,$pred,$falhos" >> "$RES/progresso.csv"
    if [ $(( dt - ultimo_print )) -ge 600 ]; then
        ultimo_print=$dt
        echo "   $(hms $dt): amostras,farl,clip=$contagens champion=$champ predições=$pred dag_runs_falhos=$falhos"
    fi
    [ "${falhos:-0}" = 0 ] || { psql_db airflow "SELECT dag_id, run_id, state FROM dag_run WHERE state = 'failed'" >&2; falha "DAG run falhou"; }
    if [ "$champ" = 200 ] && [ "${pred:-0}" -gt 0 ] 2>/dev/null; then
        break
    fi
    [ "$dt" -lt "$LIMITE_S" ] || falha "passou o limite de $(hms $LIMITE_S) sem champion e predições"
done
T_FIM=$(agora)
echo "   champion servido e $pred predições em $(hms $(( T_FIM - T0 )))"

# O que o dashboard mostra vem de /v1/metrics/live, pedido pelo próprio container do dashboard.
live=$(dc exec -T dashboard python -c "
import json, urllib.request
assert urllib.request.urlopen('http://localhost:8501/_stcore/health', timeout=5).status == 200
m = json.load(urllib.request.urlopen('http://api:8000/v1/metrics/live?window_minutes=60', timeout=10))
print(m['n_events'], m['n_predicted'])") || falha "o dashboard não está saudável ou não alcança a API"
read -r n_eventos n_preditos <<< "$live"
[ "$n_preditos" -gt 0 ] || falha "/v1/metrics/live sem predições"
echo "   dashboard saudável; /v1/metrics/live (60 min): $n_eventos eventos, $n_preditos com predição"

# Deixa a inferência rodar mais alguns minutos com o sistema todo em operação, ainda amostrando.
sleep 300
parar_amostrador
trap - EXIT

# CA-B3 ao vivo: portas publicadas pelos containers em execução.
portas=$(dc ps --format '{{range .Publishers}}{{if .PublishedPort}}{{.URL}}:{{.PublishedPort}} {{end}}{{end}}' | tr ' ' '\n' | grep . | sort -u)
fora=$(grep -v '^127\.0\.0\.1:' <<< "$portas" || true)
[ -z "$fora" ] || falha "porta publicada fora do 127.0.0.1: $fora"

# ---------------------------------------------------------------------------------------------------
# Resumo: tempos das DAGs (banco do Airflow) e pico de memória (amostras).
psql_db airflow "SELECT dag_id, state, extract(epoch FROM start_date)::bigint - $T0,
                        extract(epoch FROM end_date)::bigint - $T0
                 FROM dag_run WHERE dag_id <> 'batch_inference' ORDER BY start_date" > "$RES/dag_runs.txt"
psql_db airflow "SELECT dag_id, task_id, state, round(duration::numeric) FROM task_instance
                 WHERE dag_id <> 'batch_inference' ORDER BY start_date" > "$RES/tarefas.txt"
read -r EXT_INI EXT_FIM < <(awk -F'|' '$1 == "extract_embeddings" && $2 == "success" {print $3, $4; exit}' "$RES/dag_runs.txt") || true

LC_ALL=C awk -v t0="$T0" -v ini="${EXT_INI:-0}" -v fim="${EXT_FIM:-0}" '
    { tot[$1] += $3; if ($2 ~ /edge-sim/) edge[$1] = $3 }
    END {
        for (ts in tot) {
            if (tot[ts] > pico) { pico = tot[ts]; tpico = ts }
            d = ts - t0
            if (d >= ini && d <= fim && edge[ts] > 0 && tot[ts] > picoext) { picoext = tot[ts]; tpe = ts }
        }
        printf "pico_total_mib %.0f %d\n", pico, tpico - t0
        printf "pico_extracao_com_edge_mib %.0f %d\n", picoext, (tpe ? tpe - t0 : -1)
    }' "$RES/memoria.txt" > "$RES/picos.txt"
# Pico por serviço (o maior valor de cada container em todo o teste).
LC_ALL=C awk '{ if ($3 > m[$2]) m[$2] = $3 } END { for (c in m) printf "%s %.0f\n", c, m[c] }' "$RES/memoria.txt" \
    | sort > "$RES/pico_por_container.txt"

{
    echo "# Clone limpo — spec 010, T16"
    echo
    echo "- commit: \`$COMMIT\` ($ORIGEM, $REF)"
    echo "- início do \`up -d\`: $(date -d "@$T0" '+%Y-%m-%d %H:%M:%S')"
    echo "- build (com cache desta máquina): $(hms $BUILD_S)"
    echo "- champion servido e predições gravadas: $(hms $(( T_FIM - T0 ))) depois do \`up -d\`"
    echo "- /v1/metrics/live pelo dashboard: $n_eventos eventos, $n_preditos com predição"
    echo "- pesos: $([ -n "$MODELOS" ] && echo "copiados de $MODELOS" || echo "baixados pelo pipeline")"
    echo "- portas publicadas: $(tr '\n' ' ' <<< "$portas")"
    echo
    echo "## DAG runs (segundos desde o up)"
    echo
    echo '```'; cat "$RES/dag_runs.txt"; echo '```'
    echo
    echo "## Tarefas"
    echo
    echo '```'; cat "$RES/tarefas.txt"; echo '```'
    echo
    echo "## Memória"
    echo
    echo '```'; cat "$RES/picos.txt"; echo; cat "$RES/pico_por_container.txt"; echo '```'
} > "$RES/resumo.md"
cat "$RES/resumo.md"
echo
echo "RESULTADO: CA-B1 passou (champion e predições sem intervenção). Medidas do CA-B2 em $RES/resumo.md."
echo "Para remover: docker compose -p $PROJETO down -v && rm -rf $DESTINO"
