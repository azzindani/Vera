# POSTGRES — the database image, and moving to another major

What `vera-db` is built from, how to build it for another Postgres major, and what
moving `std` there takes. Prepared for PostgreSQL 19 on 2026-12-13; **`std` has not
moved** and still serves on 16.

## 1. What serves today

`vera-db:pg16-rum-bm25`, read from the running `std` (`SELECT version(); SELECT extname,
extversion FROM pg_extension`, 2026-12-13):

| piece | version | why it is there |
|---|---|---|
| PostgreSQL | 16.15 | |
| pgvector | 0.8.7 | `halfvec` dense, `sparsevec` sparse |
| RUM | 1.3 (tag 1.3.15) | the text arm ordered by the index: p50 404 ms against 750 ms on `ts_rank` (`docker/Dockerfile.db`) |
| pg_search | 0.25.9 | the BM25 lexical arm: 1,858 ms against 6,282 ms on the sparsevec scan at 5M (`HARDWARE.md` §6) |

`std` has one BM25 index per corpus, and no RUM index since 2026-12-25: the text arm it serves is off
(`TEXT_WEIGHT=0`). The engine runs without either (`SearchOps::has_rum()`, `has_bm25()`), slower, so a major whose extensions are
missing is a regression in latency, ✗ an outage.

## 2. Building for another major

Every version is a build argument of `docker/Dockerfile.db`, and each is pinned:
`PG_MAJOR`, `PGVECTOR_REF` (the base is `pgvector/pgvector:<ref>-pg<major>-<debian>`, ✗
the floating `pg<major>`, which already meant pgvector 1.0.0 for 19), `DEBIAN`,
`RUM_REF` (a tag or a full commit SHA) and `PG_SEARCH_REF` (its `.deb` name is built
from the major and the Debian release).

```
docker build -f docker/Dockerfile.db -t vera-db:pg19-rum-bm25 \
  --build-arg PG_MAJOR=19 --build-arg PG_SEARCH_REF=0.28.0 \
  --build-arg RUM_REF=c341a57a188fc2d6a6c44c55fc03fd0f3e43373b .
```

CI builds both majors and runs the store and pipeline tests on each (`integration-rum`,
a matrix over 16 and 19).

## 3. PostgreSQL 19, as found on 2026-12-13

| piece | on 19 | |
|---|---|---|
| PostgreSQL | 19.0 | `postgres:19`, `pgvector/pgvector:0.8.7-pg19-bookworm` |
| pgvector | 0.8.7 | the same release as `std` |
| RUM | **1.4**, commit `c341a57` (2026-11-18) | the release, 1.3.15, does not compile on 19 (`Int8GetDatum`, `MinimalTupleData`); the PG 19 fixes are on `master`, unreleased |
| pg_search | **0.28.0** | 0.25.9 has no package for 19. Warns that `key_field` is a no-op since 0.26.0 (migration 0004 still names it) |

Smoke-tested on the fixture corpus (`dev_tools/fixtures/seed.py`, 33 chunks) in a
throwaway container: migrations 0003 and 0004 apply; the text arm's query plans as
`Index Scan using chunks_tsv_rum ... Order By: (tsv <=> ...)`; `paradedb.match` returns
scored rows. That is all that was run locally; the engine's own tests on 19 are CI's.

## 4. What moving `std` takes — not done

- **Three versions move at once**, ✗ one: Postgres 16 → 19, RUM 1.3 → 1.4, pg_search
  0.25.9 → 0.28.0. pg_search is the scorer of the lexical arm, so its upgrade can move
  rankings on its own. Before `std` serves from 19, the eval and the bench run on it
  with the std settings and must reproduce the PG 16 numbers (`EVAL.md`); a difference
  is attributed before it is accepted.
- **Disk decides the route.** `std` is 155 GB (2026-12-25, `jp_kokkai` included). A second copy beside the first (dump and restore, or
  `pg_upgrade` in copy mode) needs that much free again. The routes that do not: `pg_upgrade --link` in
  place (needs both majors' binaries *and* the extensions in both, in one image, and
  RUM 1.3 → 1.4 is an `ALTER EXTENSION` across a major nobody has tested), or reloading
  every corpus from Ravel's chunk and vector stores into a fresh 19 volume, after
  dropping the 16 one. The second is the one Ravel already does (`ravel db prepare`),
  and the one that rebuilds the indexes with the new extension versions.
- **Not while a load or an eval needs the database.** It is one server for `std` and
  every test against it: on 2026-12-13 a scratch load on it crashed the server and took
  `std` with it for four minutes.
