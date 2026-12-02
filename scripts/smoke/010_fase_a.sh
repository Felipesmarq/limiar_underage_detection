#!/usr/bin/env bash
# Script de fumaça da Fase A da spec 010 (critérios CA-A1 a CA-A11; plan 010, seção 7).
#
# Uso (na raiz do repositório ou de qualquer lugar):
#   scripts/smoke/010_fase_a.sh
#
# Segurança dos dados de desenvolvimento:
# - roda num projeto compose isolado (-p limiar-smoke), com volumes e rede próprios;
# - publica em outras portas (SMOKE_PG_PORT, SMOKE_MQTT_PORT, SMOKE_MLFLOW_PORT);
# - usa cópias temporárias de contracts/db e de mlruns/;
# - ignora o .env (--env-file vazio), o que também verifica o CA-A11.
# Ao sair, sempre faz `down -v` do projeto limiar-smoke e apaga os temporários.
#
# Só precisa de Docker (com o plugin compose) e bash no host: os clientes rodam em containers.
set -euo pipefail

RAIZ="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$RAIZ"

PROJETO="${SMOKE_PROJECT:-limiar-smoke}"
REDE="${PROJETO}_limiar"
TOPICO="limiar/v1/devices/totem-01/status"
EXEMPLO_STATUS="contracts/mqtt/examples/device_status.online.json"

# Nenhuma variável LIMIAR_* do shell do usuário vaza para o teste: só valem as definidas aqui.
while IFS= read -r var; do unset "$var"; done < <(compgen -e | grep '^LIMIAR_' || true)

TMP="$(mktemp -d "${TMPDIR:-/tmp}/limiar-smoke.XXXXXX")"
chmod 755 "$TMP"
mkdir -p "$TMP/migrations" "$TMP/mlruns"
cp contracts/db/*.sql "$TMP/migrations/"
: > "$TMP/empty.env"

export LIMIAR_PG_PORT="${SMOKE_PG_PORT:-15432}"
export LIMIAR_MQTT_PORT="${SMOKE_MQTT_PORT:-11883}"
export LIMIAR_MLFLOW_PORT="${SMOKE_MLFLOW_PORT:-15000}"
export LIMIAR_MIGRATIONS_DIR="$TMP/migrations"
export LIMIAR_MLRUNS_DIR="$TMP/mlruns"
export LIMIAR_UID="$(id -u)"
export LIMIAR_GID="$(id -g)"

PG_USER="limiar"   # padrão do docker-compose.yml (o .env é ignorado aqui)

dc() { docker compose -p "$PROJETO" --env-file "$TMP/empty.env" -f "$RAIZ/docker-compose.yml" "$@"; }

limpar() {
    local rc=$?
    echo
    echo "== limpeza: down -v do projeto $PROJETO"
    dc down -v --remove-orphans >/dev/null 2>&1 || true
    # Os artefatos foram gravados pelo container com o UID do host, então o rm funciona sem root.
    rm -rf "$TMP" 2>/dev/null || docker run --rm -v "$TMP:/t" postgres:16.16-alpine rm -rf /t/migrations /t/mlruns
    rm -rf "$TMP" 2>/dev/null || true
    if [ "$rc" -eq 0 ]; then
        echo "RESULTADO: todos os critérios da Fase A passaram (CA-A1 a CA-A11)."
    else
        echo "RESULTADO: FALHOU (código $rc)." >&2
    fi
}
trap limpar EXIT

CA_ATUAL=""
ca() { CA_ATUAL="$1"; echo; echo "== $1 — $2"; }
ok() { echo "   ok: $*"; }
falha() { echo "   FALHOU [$CA_ATUAL]: $*" >&2; exit 1; }

psql_limiar() { dc exec -T postgres psql -X -q -At -v ON_ERROR_STOP=1 -U "$PG_USER" -d limiar -c "$1"; }

# Roda um script Python numa imagem com o cliente MLflow (a do próprio servidor), em container efêmero.
mlflow_py() {
    local rede="$1"; shift
    docker run --rm -i --network "$rede" -u "$(id -u):$(id -g)" -e HOME=/tmp -e GIT_PYTHON_REFRESH=quiet \
        -e MLFLOW_TRACKING_URI="$1" limiar/mlflow:3.18.0 python - "${@:2}" 2>>"$TMP/mlflow_cliente.log" \
        || { cat "$TMP/mlflow_cliente.log" >&2; return 1; }
}

# ---------------------------------------------------------------------------------------------------
echo "== preparação: projeto $PROJETO do zero (down -v)"
dc down -v --remove-orphans >/dev/null 2>&1 || true

ca "CA-A9" "nenhuma imagem com latest ou sem tag de patch"
imagens=$( { grep -E '^[[:space:]]*image:' docker-compose.yml | sed -E 's/^[[:space:]]*image:[[:space:]]*//; s/[\"'"'"']//g'
             find . -name Dockerfile -not -path './.git/*' -exec grep -hE '^[[:space:]]*FROM[[:space:]]' {} + \
                 | awk '{print $2}'; } )
[ -n "$imagens" ] || falha "nenhuma imagem encontrada"
while read -r img; do
    tag="${img##*:}"
    [ "$tag" != "$img" ] || falha "imagem sem tag: $img"
    [ "$tag" != "latest" ] || falha "imagem com latest: $img"
    # O Postgres (>= 10) versiona como MAIOR.MENOR, e o MENOR já é a versão de correção (16.16).
    # As outras imagens precisam de MAIOR.MENOR.PATCH.
    case "${img%:*}" in
        postgres|*/postgres) padrao='^[0-9]+\.[0-9]+' ;;
        *)                   padrao='^[0-9]+\.[0-9]+\.[0-9]+' ;;
    esac
    echo "$tag" | grep -Eq "$padrao" || falha "tag sem patch: $img"
    ok "$img"
done <<< "$imagens"

# ---------------------------------------------------------------------------------------------------
ca "CA-A1 + CA-A11" "docker compose up -d --wait termina com 0, sem .env"
dc up -d --wait --build || falha "up -d --wait saiu com código $?"
estados=$(dc ps -a --format '{{.Service}} {{.State}} {{.Health}} {{.ExitCode}}')
echo "$estados" | sed 's/^/   /'
for svc in postgres mosquitto mlflow; do
    echo "$estados" | grep -Eq "^$svc running healthy " || falha "$svc não está running/healthy"
done
echo "$estados" | grep -Eq '^db-migrate exited +0$' || falha "db-migrate não terminou com exit 0"
ok "postgres, mosquitto e mlflow healthy; db-migrate exited (0)"

# ---------------------------------------------------------------------------------------------------
ca "CA-A2" "bancos e objetos do contrato"
n=$(psql_limiar "SELECT count(*) FROM pg_database WHERE datname IN ('limiar','airflow','mlflow')")
[ "$n" = 3 ] || falha "esperava 3 bancos (limiar, airflow, mlflow), achei $n"
ok "bancos limiar, airflow e mlflow"
n=$(psql_limiar "SELECT count(*) FROM information_schema.schemata WHERE schema_name IN ('raw','ml')")
[ "$n" = 2 ] || falha "esperava os schemas raw e ml, achei $n"
n=$(psql_limiar "SELECT count(*) FROM information_schema.tables WHERE table_schema IN ('raw','ml') AND table_type = 'BASE TABLE'")
[ "$n" = 10 ] || falha "esperava 10 tabelas em raw/ml, achei $n"
n=$(psql_limiar "SELECT count(*) FROM information_schema.views WHERE table_schema IN ('raw','ml')")
[ "$n" = 2 ] || falha "esperava 2 views em raw/ml, achei $n"
ok "schemas raw e ml, 10 tabelas, 2 views"

# ---------------------------------------------------------------------------------------------------
ca "CA-A8" "nenhuma porta publicada em 0.0.0.0"
publicadas=$(dc ps --format '{{range .Publishers}}{{if .PublishedPort}}{{.URL}}:{{.PublishedPort}} {{end}}{{end}}' | tr ' ' '\n' | grep . || true)
[ -n "$publicadas" ] || falha "nenhuma porta publicada encontrada"
while read -r p; do
    case "$p" in
        127.0.0.1:*) ok "$p" ;;
        *) falha "porta publicada fora do 127.0.0.1: $p" ;;
    esac
done <<< "$publicadas"

# ---------------------------------------------------------------------------------------------------
ca "CA-A3" "um novo up não aplica nada"
antes=$(psql_limiar "SELECT count(*) || '|' || max(applied_at) FROM public.schema_migration")
dc up -d --wait || falha "segundo up saiu com código $?"
depois=$(psql_limiar "SELECT count(*) || '|' || max(applied_at) FROM public.schema_migration")
[ "$antes" = "$depois" ] || falha "schema_migration mudou: antes=$antes depois=$depois"
dc logs --no-log-prefix db-migrate | tail -n 1 | grep -q 'aplicadas: 0,' || falha "db-migrate não disse 'aplicadas: 0'"
ok "schema_migration igual ($antes) e 'aplicadas: 0'"

# ---------------------------------------------------------------------------------------------------
ca "CA-A10" "Fase A em repouso usa menos de 1 GB de RAM"
total_mib=$(docker stats --no-stream --format '{{.Name}} {{.MemUsage}}' $(dc ps -q) | LC_ALL=C awk '
    { split($2, a, /[A-Za-z]+/); v = a[1]; u = $2; gsub(/[0-9.]/, "", u)
      if (u == "GiB") v *= 1024; else if (u == "KiB") v /= 1024; else if (u == "B") v /= 1048576
      printf "   %-40s %8.1f MiB\n", $1, v > "/dev/stderr"; s += v }
    END { printf "%.0f", s }')
[ "$total_mib" -lt 1024 ] || falha "soma em repouso = ${total_mib} MiB (>= 1024)"
ok "soma em repouso = ${total_mib} MiB"

# ---------------------------------------------------------------------------------------------------
ca "CA-A6" "mensagem retained sobrevive a restart do mosquitto"
dc exec -T mosquitto mosquitto_pub -h localhost -q 1 -r -t "$TOPICO" -s < "$EXEMPLO_STATUS" \
    || falha "mosquitto_pub falhou"
dc restart mosquitto >/dev/null
dc up -d --wait mosquitto >/dev/null 2>&1 || falha "mosquitto não voltou healthy"
recebida=$(dc exec -T mosquitto mosquitto_sub -h localhost -q 1 -t "$TOPICO" -C 1 -W 10) \
    || falha "nenhuma mensagem retained em $TOPICO depois do restart"
[ "$(tr -d '[:space:]' <<< "$recebida")" = "$(tr -d '[:space:]' < "$EXEMPLO_STATUS")" ] \
    || falha "a mensagem recebida difere de $EXEMPLO_STATUS"
ok "$TOPICO entregue igual ao exemplo depois do restart"

# ---------------------------------------------------------------------------------------------------
ca "CA-A7" "run com parâmetro, métrica e artefato via rede do compose"
run_id=$(mlflow_py "$REDE" "http://mlflow:5000" <<'PY'
import mlflow, os, tempfile
mlflow.set_experiment("smoke-010")
with mlflow.start_run(run_name="smoke-fase-a") as run:
    mlflow.log_param("alpha", "0.5")
    mlflow.log_metric("f2_at_18", 0.87)
    d = tempfile.mkdtemp()
    p = os.path.join(d, "smoke.txt")
    with open(p, "w") as f:
        f.write("limiar smoke 010\n")
    mlflow.log_artifact(p)
    print("RUN_ID=" + run.info.run_id)
PY
) || falha "o cliente MLflow em container efêmero falhou"
run_id=$(sed -n 's/^RUN_ID=//p' <<< "$run_id")
[ -n "$run_id" ] || falha "o cliente MLflow não devolveu o run_id"
ok "run $run_id registrado via http://mlflow:5000"

checar_run() {
    # Pela porta publicada no host (o que a UI usa), com o Host: 127.0.0.1:<porta>.
    mlflow_py host "http://127.0.0.1:${LIMIAR_MLFLOW_PORT}" "$run_id" <<'PY'
import sys, mlflow
from mlflow.tracking import MlflowClient
c = MlflowClient()
r = c.get_run(sys.argv[1])
assert r.data.params.get("alpha") == "0.5", r.data.params
assert abs(r.data.metrics.get("f2_at_18", -1) - 0.87) < 1e-9, r.data.metrics
arts = [a.path for a in c.list_artifacts(sys.argv[1])]
assert "smoke.txt" in arts, arts
PY
}
checar_run || falha "o run não aparece pela porta do host (UI)"
ok "run visível em http://localhost:${LIMIAR_MLFLOW_PORT} com parâmetro, métrica e artefato"

arquivo=$(find "$LIMIAR_MLRUNS_DIR" -type f -name smoke.txt -path "*${run_id}*" | head -n 1)
[ -n "$arquivo" ] || falha "artefato smoke.txt não encontrado em $LIMIAR_MLRUNS_DIR"
dono=$(stat -c '%u:%g' "$arquivo")
[ "$dono" = "$(id -u):$(id -g)" ] || falha "artefato com dono $dono, esperado $(id -u):$(id -g)"
ok "artefato em ${arquivo#"$TMP/"} com dono $dono (host)"

dc restart mlflow >/dev/null
dc up -d --wait mlflow >/dev/null 2>&1 || falha "mlflow não voltou healthy depois do restart"
checar_run || falha "o run sumiu depois de restart do mlflow"
ok "run continua lá depois de docker compose restart mlflow"

# ---------------------------------------------------------------------------------------------------
ca "CA-A4" "migração nova aplicada no próximo up, sem perder dados"
psql_limiar "INSERT INTO raw.device (device_id, site_label) VALUES ('totem-smoke', 'antes da migração 02')"
linhas_antes=$(psql_limiar "SELECT count(*) FROM public.schema_migration")
cat > "$LIMIAR_MIGRATIONS_DIR/02_teste.sql" <<'SQL'
-- Migração temporária do script de fumaça (CA-A4).
CREATE TABLE public.smoke_teste (id INTEGER PRIMARY KEY);
INSERT INTO public.smoke_teste VALUES (1);
SQL
dc up -d --wait || falha "up com a migração 02 saiu com código $?"
dc logs --no-log-prefix db-migrate | tail -n 1 | grep -q 'aplicadas: 1,' || falha "db-migrate não disse 'aplicadas: 1'"
n=$(psql_limiar "SELECT count(*) FROM public.schema_migration")
[ "$n" = $((linhas_antes + 1)) ] || falha "schema_migration tem $n linhas, esperava $((linhas_antes + 1))"
[ "$(psql_limiar "SELECT count(*) FROM public.smoke_teste")" = 1 ] || falha "tabela da migração 02 não existe"
[ "$(psql_limiar "SELECT site_label FROM raw.device WHERE device_id = 'totem-smoke'")" = "antes da migração 02" ] \
    || falha "o dado inserido antes da migração sumiu"
ok "02_teste.sql aplicada, dado anterior preservado"
# Desfaz.
psql_limiar "DROP TABLE public.smoke_teste; DELETE FROM public.schema_migration WHERE filename = '02_teste.sql'; DELETE FROM raw.device WHERE device_id = 'totem-smoke'"
rm -f "$LIMIAR_MIGRATIONS_DIR/02_teste.sql"
ok "migração temporária desfeita"

# ---------------------------------------------------------------------------------------------------
ca "CA-A5" "migração aplicada e editada: db-migrate falha e os dependentes não sobem"
cp "$LIMIAR_MIGRATIONS_DIR/01_schema.sql" "$TMP/01_schema.sql.orig"
echo "-- edição depois de aplicada (CA-A5)" >> "$LIMIAR_MIGRATIONS_DIR/01_schema.sql"
dc stop mlflow >/dev/null 2>&1   # o mlflow depende do db-migrate (service_completed_successfully)
set +e
dc up -d --wait >"$TMP/up_ca5.log" 2>&1
rc_up=$?
set -e
[ "$rc_up" -ne 0 ] || falha "up deveria falhar com 01_schema.sql editado"
codigo=$(docker inspect -f '{{.State.ExitCode}}' "$(dc ps -a -q db-migrate)")
[ "$codigo" -ne 0 ] || falha "db-migrate saiu com 0"
dc logs --no-log-prefix db-migrate | grep -q 'migração 01_schema.sql foi alterada depois de aplicada' \
    || falha "a mensagem do db-migrate não cita 01_schema.sql"
estado_mlflow=$(dc ps -a --format '{{.Service}} {{.State}}' | awk '$1 == "mlflow" {print $2}')
[ "$estado_mlflow" != "running" ] || falha "mlflow subiu mesmo com o db-migrate falhando"
ok "db-migrate saiu com $codigo citando 01_schema.sql; mlflow ficou $estado_mlflow"
# Desfaz e confere que tudo volta.
cp "$TMP/01_schema.sql.orig" "$LIMIAR_MIGRATIONS_DIR/01_schema.sql"
dc up -d --wait >/dev/null 2>&1 || falha "o up depois de desfazer a edição falhou"
ok "arquivo restaurado; up volta a passar"
