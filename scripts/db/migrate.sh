#!/bin/sh
# Executor de migrações do banco "limiar" (ADR 0010; spec 010, R12; plan 010, seção 4).
#
# Roda no serviço db-migrate (imagem do Postgres, que já tem psql e sha256sum), uma vez a cada `up`.
# - Aplica, em ordem, os arquivos $MIGRATIONS_DIR/NN_*.sql (NN >= 01) ainda não aplicados,
#   cada um numa transação, e registra nome + SHA-256 em public.schema_migration.
# - Sai com código 1, sem aplicar nada, se um arquivo já aplicado tiver sido editado.
# - Um advisory lock garante que só uma execução por vez mexe no banco.
# Conexão pelas variáveis padrão do libpq: PGHOST, PGPORT, PGUSER, PGPASSWORD, PGDATABASE.
set -eu

MIGRATIONS_DIR="${MIGRATIONS_DIR:-/migrations}"

erro() {
    echo "db-migrate: ERRO: $*" >&2
    exit 1
}

[ -d "$MIGRATIONS_DIR" ] || erro "pasta de migrações não encontrada: $MIGRATIONS_DIR"

# --- 1. Lista e valida os arquivos (antes de tocar no banco) ---------------------------------
arquivos=""
numeros=""
for caminho in "$MIGRATIONS_DIR"/[0-9][0-9]_*.sql; do
    [ -e "$caminho" ] || continue                  # glob sem correspondência
    nome=$(basename "$caminho")
    [ "$nome" = "00_databases.sql" ] && continue   # aplicado pelo initdb, não aqui
    num=${nome%%_*}
    [ "$num" = "00" ] && erro "$nome: o número 00 é reservado para 00_databases.sql (initdb)"
    # Só caracteres seguros: o nome vai como literal no SQL gerado abaixo.
    echo "$nome" | grep -Eq '^[0-9]{2}_[A-Za-z0-9_.-]+\.sql$' \
        || erro "$nome: nome inválido (use NN_descricao.sql, só letras, números, '_', '-' e '.')"
    case " $numeros " in
        *" $num "*) erro "há mais de uma migração com o número $num em $MIGRATIONS_DIR" ;;
    esac
    # O executor abre a transação; o arquivo não pode ter BEGIN/COMMIT/ROLLBACK próprios.
    if grep -Eiq '^[[:space:]]*(BEGIN|COMMIT|ROLLBACK|START[[:space:]]+TRANSACTION)[[:space:]]*;' "$caminho"; then
        erro "$nome contém BEGIN/COMMIT/ROLLBACK; o executor já abre a transação (contracts/db/README.md)"
    fi
    numeros="$numeros $num"
    arquivos="$arquivos $nome"
done
# Ordena por nome (= por número, já que são dois dígitos e não há repetidos).
arquivos=$(for a in $arquivos; do echo "$a"; done | sort)
total=$(echo "$arquivos" | grep -c . || true)

echo "db-migrate: $total migração(ões) em $MIGRATIONS_DIR"

# --- 2. Gera o script psql ---------------------------------------------------------------------
# Tudo roda numa sessão só, para o advisory lock valer do começo ao fim.
# Primeira passada: confere o SHA-256 de todas as já aplicadas. Segunda: aplica as novas.
script=$(mktemp)
trap 'rm -f "$script"' EXIT

{
    echo '\set ON_ERROR_STOP 1'
    echo '\set QUIET 1'
    echo "SET client_min_messages = warning;"
    echo "SELECT pg_advisory_lock(hashtext('limiar.schema_migration')) AS lock \\gset"
    cat <<'SQL'
CREATE TABLE IF NOT EXISTS public.schema_migration (
    filename    TEXT PRIMARY KEY,
    sha256      CHAR(64) NOT NULL,
    applied_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
SQL
    echo '\set aplicadas 0'
    echo '\set ja_aplicadas 0'

    for nome in $arquivos; do
        sha=$(sha256sum "$MIGRATIONS_DIR/$nome" | cut -d' ' -f1)
        cat <<SQL
SELECT EXISTS (SELECT 1 FROM public.schema_migration
               WHERE filename = '$nome' AND sha256 <> '$sha') AS alterada \gset
\if :alterada
\echo 'db-migrate: ERRO: migração $nome foi alterada depois de aplicada; crie uma nova migração'
DO \$\$ BEGIN RAISE EXCEPTION 'migração $nome foi alterada depois de aplicada'; END \$\$;
\endif
SQL
    done

    for nome in $arquivos; do
        sha=$(sha256sum "$MIGRATIONS_DIR/$nome" | cut -d' ' -f1)
        cat <<SQL
SELECT NOT EXISTS (SELECT 1 FROM public.schema_migration WHERE filename = '$nome') AS pendente \gset
\if :pendente
\echo 'db-migrate: aplicando $nome'
BEGIN;
\i '$MIGRATIONS_DIR/$nome'
INSERT INTO public.schema_migration (filename, sha256) VALUES ('$nome', '$sha');
COMMIT;
SELECT :aplicadas + 1 AS aplicadas \gset
\else
SELECT :ja_aplicadas + 1 AS ja_aplicadas \gset
\endif
SQL
    done

    # Arquivos registrados que sumiram da pasta: só avisa (o banco já tem a mudança).
    names_sql=$(for a in $arquivos; do printf "'%s'," "$a"; done)
    cat <<SQL
SELECT string_agg(filename, ', ' ORDER BY filename) AS sumidas
FROM public.schema_migration WHERE filename NOT IN (${names_sql}'') \gset
\if :{?sumidas}
\echo 'db-migrate: AVISO: aplicadas no banco mas ausentes da pasta:' :sumidas
\endif
SELECT format('aplicadas: %s, já aplicadas: %s', :aplicadas, :ja_aplicadas) AS resumo \gset
\echo 'db-migrate:' :resumo
SQL
} > "$script"

# --- 3. Executa ----------------------------------------------------------------------------------
# psql devolve 3 em erro de script; qualquer falha vira código 1.
if ! psql -X -v ON_ERROR_STOP=1 -f "$script"; then
    erro "migração interrompida; nada do arquivo que falhou foi aplicado"
fi
