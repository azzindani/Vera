#!/usr/bin/env bash
# load_corpus.sh CORPUS...: load finished Ravel bundles into `std`, one after another, ready to be served.
#
#   PGPASSWORD=... RAVEL=/c/Github/Ravel dev_tools/load_corpus.sh us_constitution eu_treaties
#   ... dev_tools/load_corpus.sh fi_statutes=fi_finlex_1.1   # SCHEMA=BUNDLE: a new build beside the one served
#
# Per corpus: its schema, `ravel db prepare` (tables, vectors, clusters, canary, indexes), the per-schema
# migrations `prepare` does not apply (migrations/README.md), its references. ! A schema that already holds
# chunks is refused: a reload is `ravel db prepare --replace`, by hand. ! One at a time: three loads at once
# made the machine unusable (2026-12-12). It serves nothing: add the domain to config/domains.std.json.
set -euo pipefail
: "${PGPASSWORD:?the database password}" "${RAVEL:=../Ravel}"
C=${DB_CONTAINER:-vera-db} PORT=${DB_PORT:-25432} DB=${DB_NAME:-std} U=${DB_USER:-vera}
HERE=$(cd "$(dirname "$0")/.." && pwd)
q() { docker exec -i "$C" psql -U "$U" -d "$DB" -v ON_ERROR_STOP=1 -At "$@"; }
for arg in "$@"; do
  c=${arg%%=*} b=${arg#*=}
  [[ $c =~ ^[a-z][a-z0-9_]*$ ]] || { echo "✗ $c is not a corpus name"; exit 2; }
  [[ $b =~ ^[a-z][a-z0-9_.]*$ ]] || { echo "✗ $b is not a bundle name"; exit 2; }
  B="$RAVEL/work/std/bundles/$b"; [ -f "$B/manifest.json" ] || { echo "✗ no bundle at $B"; exit 2; }
  if [ "$(q -c "SELECT to_regclass('$c.chunks') IS NOT NULL")" = t ] && [ "$(q -c "SELECT EXISTS (SELECT 1 FROM $c.chunks)")" = t ]; then
    echo "✗ $c already holds chunks"; exit 2
  fi
  t0=$SECONDS; q -c "CREATE SCHEMA IF NOT EXISTS $c" >/dev/null
  DSN="host=127.0.0.1 port=$PORT dbname=$DB user=$U options=-csearch_path=$c,public"
  (cd "$RAVEL" && PYTHONUTF8=1 uv run --no-sync ravel db prepare "work/std/bundles/$b" --dsn "$DSN" \
    --tolerance 0.01 --index-workers "${INDEX_WORKERS:-2}" --no-text-index)
  for m in 0008_article_key 0009_citation_index 0011_article_titles 0012_chunk_bits; do
    { echo "SET search_path = $c, public;"; cat "$HERE/migrations/$m.sql"; } | q >/dev/null; echo "  $c · $m"
  done
  R="work/std/references/$b/chunk_refs.parquet"
  id=$(grep -o '"corpus_id": *"[a-z0-9_]*"' "$B/manifest.json" | head -1 | cut -d'"' -f4)
  if [ -f "$RAVEL/$R" ]; then
    (cd "$RAVEL" && PYTHONUTF8=1 uv run --no-sync ravel db references "$id" --from "$R" --dsn "$DSN")
    { echo "SET search_path = $c, public;"; cat "$HERE/migrations/0010_refs_target_index.sql"; } | q >/dev/null; echo "  $c · 0010_refs_target_index"
  fi
  q -c "SELECT '$c loaded: ' || (SELECT count(*) FROM $c.chunks) || ' chunks, ' || (SELECT count(*) FROM $c.clusters) || ' clusters, ' || (SELECT count(*) FROM $c.chunk_bits) || ' bit rows'"
  echo "  in $((SECONDS - t0)) s"
done
