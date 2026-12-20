-- An article's designation as one key, and an index on it: the named-article lookup
-- (crates/mcp/src/articles.rs, CITATIONS_FILE). Applied per corpus schema, by hand:
--
--   psql "$DATABASE_URL" -c "SET search_path = fr_legi, public" -f migrations/0008_article_key.sql
--
-- ! The function's strip is config/citations.json's `strip`, character for character: the
-- engine normalises a question's designation with the file, the database a stored
-- `article` with this. `articles::tests::the_database_normalises_with_the_file_s_strip`
-- holds them together. Change both, then REINDEX every schema.
--
-- Measured before it was built (dev_tools/eval/studies/named_article_sim.py, 2026-12-20):
-- 1,429 questions outside Indonesia, Recall@5 1,050 -> 1,068, Recall@25 1,295 -> 1,304.
CREATE OR REPLACE FUNCTION public.vera_article_key(a text) RETURNS text
LANGUAGE sql IMMUTABLE PARALLEL SAFE STRICT AS $$
  SELECT regexp_replace(
           regexp_replace(lower(regexp_replace(a, '^(?:art(?:icle|ículo|iculo|ikel|\.)?|section|sec\.|s\.|§+|第)\s*|\s*(?:條|条|§)$', '', 'gi')), '\s+', '', 'g'),
           '^([a-z])\.', '\1')
$$;

-- Partial, as the lookup reads it: `article IS NOT NULL`.
CREATE INDEX IF NOT EXISTS chunks_article_key_idx ON chunks (public.vera_article_key(article))
  WHERE article IS NOT NULL;
ANALYZE chunks;
