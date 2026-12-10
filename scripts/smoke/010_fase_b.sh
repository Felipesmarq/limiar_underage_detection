#!/usr/bin/env bash
# Checagens da Fase B da spec 010 sobre o compose completo (CA-B3 e as regras R3, R4 e R6).
#
# Uso (na raiz do repositório ou de qualquer lugar):
#   scripts/smoke/010_fase_b.sh
#
# Não sobe nenhum container do projeto: lê o compose resolvido (`docker compose config`) com o .env
# ignorado e sem nenhuma variável LIMIAR_* do shell. Leva poucos segundos. O critério de ponta a
# ponta (CA-B1) e o pico de memória (CA-B2) ficam no scripts/smoke/010_clone_limpo.sh, que leva horas.
#
# Só precisa de Docker (com o plugin compose) e bash no host: a análise do JSON roda num container.
set -euo pipefail

RAIZ="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$RAIZ"

while IFS= read -r var; do unset "$var"; done < <(compgen -e | grep '^LIMIAR_' || true)

TMP="$(mktemp -d "${TMPDIR:-/tmp}/limiar-smoke-b.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT
: > "$TMP/empty.env"

CA_ATUAL=""
ca() { CA_ATUAL="$1"; echo; echo "== $1 — $2"; }
ok() { echo "   ok: $*"; }
falha() { echo "   FALHOU [$CA_ATUAL]: $*" >&2; echo "RESULTADO: FALHOU." >&2; exit 1; }

# ---------------------------------------------------------------------------------------------------
ca "CA-A11" "o compose completo resolve sem .env e sem variáveis LIMIAR_* no shell"
docker compose -p limiar-smoke-b --env-file "$TMP/empty.env" -f docker-compose.yml config --format json \
    > "$TMP/compose.json" 2> "$TMP/config.err" || { cat "$TMP/config.err" >&2; falha "docker compose config falhou"; }
ok "docker compose config resolveu $(grep -o '"image"' "$TMP/compose.json" | wc -l) imagens"

# ---------------------------------------------------------------------------------------------------
ca "CA-A9" "nenhuma imagem com latest ou sem tag de patch (compose e Dockerfiles)"
imagens=$( { grep -E '^[[:space:]]*image:' docker-compose.yml | sed -E 's/^[[:space:]]*image:[[:space:]]*//; s/[\"'"'"']//g'
             find . -name Dockerfile -not -path './.git/*' -exec grep -hE '^[[:space:]]*FROM[[:space:]]' {} + \
                 | awk '{print $2}'; } | sort -u )
while read -r img; do
    tag="${img##*:}"
    [ "$tag" != "$img" ] || falha "imagem sem tag: $img"
    [ "$tag" != "latest" ] || falha "imagem com latest: $img"
    case "${img%:*}" in
        postgres|*/postgres) padrao='^[0-9]+\.[0-9]+' ;;   # o Postgres versiona como MAIOR.CORREÇÃO
        *)                   padrao='^[0-9]+\.[0-9]+\.[0-9]+' ;;
    esac
    echo "$tag" | grep -Eq "$padrao" || falha "tag sem patch: $img"
    ok "$img"
done <<< "$imagens"

# ---------------------------------------------------------------------------------------------------
# CA-A8, R3, R4 e R6 sobre o JSON resolvido. A saída tem uma linha por checagem: "ok ..." ou "FALHA ...".
# O programa vai por -c e o JSON pela entrada padrão.
read -r -d '' ANALISE <<'PY' || true
import json, sys
c = json.load(sys.stdin)
svcs = c["services"]
UM_TIRO = {"db-migrate", "airflow-init"}           # rodam uma vez e terminam
LEEM_DATA = {"edge-sim", "airflow-init", "airflow-apiserver", "airflow-scheduler", "airflow-dag-processor"}

def out(ok, ca, msg):
    print(("ok" if ok else "FALHA"), ca, msg, sep="\t")

# CA-A8: toda porta publicada em 127.0.0.1.
n = 0
for nome, s in sorted(svcs.items()):
    for p in s.get("ports", []):
        n += 1
        out(p.get("host_ip") == "127.0.0.1", "CA-A8", f"{nome}: {p.get('host_ip')}:{p.get('published')} -> {p.get('target')}")
out(n > 0, "CA-A8", f"{n} portas publicadas no total")

# R4: todo serviço com mem_limit; soma <= 8 GiB.
total = 0
for nome, s in sorted(svcs.items()):
    lim = s.get("mem_limit")
    out(lim is not None, "R4", f"{nome}: mem_limit {int(lim) // 2**20 if lim else '—'} MiB")
    total += int(lim or 0)
perm = sum(int(s.get("mem_limit") or 0) for n_, s in svcs.items() if n_ not in UM_TIRO)
out(total <= 8 * 2**30, "R4", f"soma dos limites {total // 2**20} MiB (<= 8192); sem os de um tiro: {perm // 2**20} MiB")

# R3: todo serviço de longa duração com healthcheck.
for nome, s in sorted(svcs.items()):
    if nome in UM_TIRO:
        continue
    hc = s.get("healthcheck") or {}
    out(bool(hc.get("test")) and not hc.get("disable"), "R3", f"{nome}: healthcheck")

# R6: só edge-sim e Airflow montam data/ (o caminho do volume termina em /data no host).
for nome, s in sorted(svcs.items()):
    monta = any(v.get("type") == "bind" and v.get("source", "").rstrip("/").endswith("/data")
                for v in s.get("volumes", []))
    if monta:
        out(nome in LEEM_DATA, "R6", f"{nome} monta data/ (permitido)" if nome in LEEM_DATA else f"{nome} monta data/ sem poder")
    if nome == "edge-sim":
        ro = all(v.get("read_only") for v in s.get("volumes", [])
                 if v.get("type") == "bind" and v.get("source", "").rstrip("/").endswith("/data"))
        out(monta and ro, "R6", "edge-sim monta data/ só para leitura")
PY
docker run --rm -i python:3.11.18-slim python -c "$ANALISE" < "$TMP/compose.json" > "$TMP/analise.txt" \
    || falha "a análise do compose falhou"
[ -s "$TMP/analise.txt" ] || falha "a análise do compose não produziu saída"
CA_ATUAL="CA-A8/R3/R4/R6"
while IFS=$'\t' read -r estado criterio msg; do
    CA_ATUAL="$criterio"
    [ "$estado" = ok ] || falha "$msg"
    ok "[$criterio] $msg"
done < "$TMP/analise.txt"

echo
echo "RESULTADO: as checagens da Fase B passaram (CA-A8, CA-A9 e CA-A11 com todos os serviços; R3, R4 e R6)."
