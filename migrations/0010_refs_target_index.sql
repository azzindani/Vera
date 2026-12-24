-- Which passages refer to this one: the index `SearchOps::referring` reads (REFERRED_BY_MAX),
-- `chunk_refs` looked up by its target. Applied per corpus schema, by hand:
--
--   psql "$DATABASE_URL" -c "SET search_path = hk_elegislation, public" -f migrations/0010_refs_target_index.sql
--
-- ! Optional: without it the same answer costs a scan of `chunk_refs` a read.
CREATE INDEX IF NOT EXISTS chunk_refs_target_idx ON chunk_refs (target_id);
