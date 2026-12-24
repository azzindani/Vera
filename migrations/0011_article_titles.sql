-- The titles of the passages that carry an article number, in an index: the named-article lookup
-- (`SearchOps::named_articles`) reads them there, ✗ each from its row. Applied per corpus schema,
-- by hand, after 0008:
--
--   psql "$DATABASE_URL" -c "SET search_path = jp_egov, public" -f migrations/0011_article_titles.sql
--
-- ! Optional: the statement is the same without it, and slower. `article` is included because
-- Postgres answers from an index alone only when it holds every column the query names, the one
-- inside the function too. ! The scan is index-only for pages VACUUM has marked all-visible.
--
-- ! `octet_length(article) <= 200`, here and in the statement: an index entry holds 2,704 bytes, and
-- `eu_lex` has headings of 2,728 ("ANNEX II" in 23 languages) that no question's designation can equal.
-- Change both, or the index is not used.
--
-- Measured before it was built (2026-12-24, a copy of jp_egov): the 14,825 passages that are a
-- 第三条 cost 457 pages, ✗ 14,420, for the same result.
CREATE INDEX IF NOT EXISTS chunks_article_title_idx
  ON chunks (public.vera_article_key(article)) INCLUDE (article, about, identifier, id)
  WHERE article IS NOT NULL AND indexable AND dense IS NOT NULL AND octet_length(article) <= 200;
VACUUM (ANALYZE) chunks;
