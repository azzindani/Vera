-- One bit a dimension of every vector, in cluster order: a gate shortlists on it and reads the full
-- vectors of the shortlist alone (`SearchOps::nearest_in_clusters`, GATE_SHORTLIST). Applied per
-- corpus schema, by hand, after `chunk_vectors` exists:
--
--   psql "$DATABASE_URL" -c "SET search_path = de_gii, public" -f migrations/0012_chunk_bits.sql
--
-- ! Optional: an engine finding no `chunk_bits` reads the full vectors, as before. ! A copy of
-- `chunk_vectors`, so it is made again whenever that is: a stale one would shortlist from another
-- corpus. A new corpus is a new schema, which is why nothing keeps the two in step.
--
-- Measured before it was served (dev_tools/eval/studies/short_vectors.py, 2026-12-25): of 26
-- questions at 18 gates each, the 240 nearest by bits held the best passage 463 times of 468, the
-- worst gap 0.009 of cosine. 2.0 GB for all of std, beside 25.5 GB of full vectors.
CREATE TABLE IF NOT EXISTS chunk_bits AS
  SELECT cluster_id, id, binary_quantize(dense) AS bits
    FROM chunk_vectors ORDER BY cluster_id, id;
CREATE INDEX IF NOT EXISTS chunk_bits_cluster_idx ON chunk_bits (cluster_id);
VACUUM (ANALYZE) chunk_bits;
