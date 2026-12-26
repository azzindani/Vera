"""Serve one corpus through the engine and score it: a measurement in one command.

    python dev_tools/eval/eval_corpus.py ca_laws
    python dev_tools/eval/eval_corpus.py id_reg_markdown --split fresh --label v6
    python dev_tools/eval/eval_corpus.py ca_laws --set DOMAIN_FLOOR=0.45   # sweep a knob
    python dev_tools/eval/eval_corpus.py std_all                           # every corpus, one engine
    python dev_tools/eval/eval_corpus.py std_all --engine http://127.0.0.1:8082   # the one running there

Everything a run depends on is in git: how the corpus is served (`corpora.json`), the
algorithms (`config/`), the overlay (`docker-compose.eval.yml`) and the question set. The
data is not: the database volume and the Ravel bundle it was prepared from are named, and
`ravel build` / `ravel db prepare` make them again.

1. The corpus's database container is started from its prepared volume if it is not
   running. It is never created over a volume another container holds.
2. The engine is recreated against it (`--no-deps`), with the bundle's vocabulary and
   the corpus's algorithms, and waited on until healthy.
3. `e2e.py` scores the question set through the running engine over HTTP; the per-case
   results are written beside the summary in `--out`.

`--engine` skips 1 and 2 and scores a running engine with the settings it was started with: the stack on 2 vCPU /
8 GB (`docker-compose.std-2cpu.yml`), whose database holds the volume.

! The connection string carries the password and is never printed (CLAUDE.md §7.14).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
DB_IMAGE = "vera-db:pg16-rum-bm25"
DB_ARGS = [
    "postgres", "-c", "shared_preload_libraries=pg_search", "-c", "shared_buffers=512MB",
    "-c", "maintenance_work_mem=1GB", "-c", "max_connections=120",
]  # fmt: skip


def _docker(*args: str, check: bool = True) -> str:
    done = subprocess.run(["docker", *args], capture_output=True, text=True, check=False)
    if check and done.returncode:
        sys.exit(f"docker {args[0]}: {done.stderr.strip()[-400:]}")
    return done.stdout.strip()


def _password() -> str:
    """The prepared databases' password: `$EVAL_DB_PASSWORD`, else `.env`'s."""
    if os.environ.get("EVAL_DB_PASSWORD"):
        return os.environ["EVAL_DB_PASSWORD"]
    env = ROOT / ".env"
    if env.is_file():
        for line in env.read_text("utf-8").splitlines():
            if line.startswith("POSTGRES_PASSWORD="):
                return line.split("=", 1)[1].strip()
    sys.exit("no database password: set EVAL_DB_PASSWORD, or POSTGRES_PASSWORD in .env")


def _database(db: dict[str, object]) -> None:
    name, volume, port = str(db["container"]), str(db["volume"]), int(str(db["port"]))
    state = _docker("ps", "-a", "--filter", f"name=^{name}$", "--format", "{{.State}}")
    if state == "running":
        return
    if state:
        _docker("start", name)
    else:
        if not _docker("volume", "ls", "-q", "--filter", f"name=^{volume}$"):
            sys.exit(
                f"no volume {volume}: prepare one with `ravel db prepare <bundle> --dsn ...` "
                "into a fresh vera-db:pg16-rum-bm25 (corpora.json `_doc`)"
            )
        holders = _docker("ps", "-q", "--filter", f"volume={volume}")
        if holders:
            sys.exit(f"volume {volume} is held by container {holders}: not opened twice")
        _docker(
            "run", "-d", "--name", name, "-v", f"{volume}:/var/lib/postgresql/data",
            "-p", f"127.0.0.1:{port}:5432", DB_IMAGE, *DB_ARGS,
        )  # fmt: skip
    for _ in range(60):
        if "accepting" in _docker("exec", name, "pg_isready", check=False):
            return
        time.sleep(1)
    sys.exit(f"{name} did not accept connections in 60 s")


def _engine(env: dict[str, str]) -> None:
    # ! `eval.env`, ✗ the operator's `.env`: a knob not in corpora.json runs at its default.
    compose = [
        "compose", "--env-file", str(HERE / "eval.env"),
        "-f", str(ROOT / "docker-compose.yml"),
        "-f", str(ROOT / "docker-compose.eval.yml"),
    ]  # fmt: skip
    for service, extra in (("embed", []), ("engine", ["--force-recreate"])):
        done = subprocess.run(
            ["docker", *compose, "up", "-d", "--no-build", "--no-deps", *extra, service],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if done.returncode:
            sys.exit(f"compose up {service}: {done.stderr.strip()[-400:]}")
    for _ in range(120):
        status = _docker("ps", "--filter", "name=^vera-mcp$", "--format", "{{.Status}}")
        if "(healthy)" in status:
            break
        # ! An engine that refused to serve restarts forever: stop at the first refusal,
        # ✗ wait out the timeout (a wrong password cost 4 minutes a set).
        if "Restarting" in status:
            logs = subprocess.run(["docker", "logs", "--tail", "20", "vera-mcp"],
                                  capture_output=True, text=True, check=False)
            refusal = [line for line in (logs.stdout + logs.stderr).splitlines()
                       if "refusing to serve" in line]
            sys.exit(f"the engine refused to serve: {refusal[-1] if refusal else status}")
        time.sleep(2)
    else:
        sys.exit("the engine did not become healthy in 240 s: docker logs vera-mcp")
    logs = subprocess.run(
        ["docker", "logs", "vera-mcp"], capture_output=True, text=True, check=False
    )
    for line in (logs.stdout + logs.stderr).splitlines()[-200:]:
        if any(word in line for word in ("canary", "ready", "algorithm")):
            print("  engine:", line[-160:], file=sys.stderr)


def _running(url: str) -> None:
    """Say which engine answers at `url`, or stop."""
    try:
        with urllib.request.urlopen(f"{url}/health", timeout=10) as r:
            health = json.load(r)
    except OSError as e:
        sys.exit(f"{url}: no engine answers ({e})")
    print(f"engine at {url} as it runs · {health['domains']} domains · {health['clusters']} clusters", flush=True)


def _score(stem: Path, set_corpus: dict, split: str, harness_base: dict[str, str],
           ravel: Path, password: str) -> int:
    """Run `e2e.py` on one question set through the running engine; its exit code."""
    db = set_corpus["db"]
    schema = db.get("schema")
    options = f" options='-c search_path={schema},public'" if schema else ""
    env = dict(
        harness_base,
        BM25_VOCAB=str(ravel / set_corpus["bundle"] / "corpus.bm25.json"),
        DATABASE_URL=(
            f"host=127.0.0.1 port={db['port']} dbname={db['name']} user={db['user']} "
            f"password={password}{options}"
        ),
        EVAL_QUERIES=(
            set_corpus["fresh_queries"] if split == "fresh" else set_corpus["queries"]
        ),
        EVAL_SPLIT=split,
        EVAL_CASES_OUT=f"{stem}.cases.json",
    )
    with open(f"{stem}.txt", "w", encoding="utf-8") as summary:
        done = subprocess.run(
            [sys.executable, "-X", "utf8", str(HERE / "harness" / "e2e.py")],
            cwd=ROOT, env=env, stdout=summary, stderr=subprocess.STDOUT, check=False,
        )
    return done.returncode


def _aggregate(parts: list[tuple[str, Path]]) -> str:
    """One report over every question set: each set's Recall, the total, and how often the
    right domain answered. Read from the per-case files, so it is the sets' own numbers."""
    cuts = (5, 10, 15, 20, 25)
    lines, total = [], []
    for name, stem in parts:
        cases = json.loads(Path(f"{stem}.cases.json").read_text("utf-8"))
        real = [c for c in cases if c["type"] != "out_of_domain"]
        ood = [c for c in cases if c["type"] == "out_of_domain"]
        total += [(name, c) for c in cases]
        lines.append(_row(name, real, ood, cuts))
    real = [c for _, c in total if c["type"] != "out_of_domain"]
    ood = [c for _, c in total if c["type"] == "out_of_domain"]
    head = f"{'set':22} {'n':>5}  " + "  ".join(f"@{k:<4}" for k in cuts) + \
        "   MRR    right domain   off-topic refused   served elsewhere"
    return "\n".join([head, *lines, _row("ALL", real, ood, cuts), *_whole(real, cuts)])


def _whole(real: list[dict], cuts: tuple[int, ...]) -> list[str]:
    """Pooled, for sets whose answers rest on several provisions (`HUMAN.md`): the share
    of labelled provisions found, how often ALL of them were, and for answers resting on
    two instruments or more the share of instruments reached; then Recall by level."""
    out = []
    cov = [c["coverage"] for c in real if c.get("coverage")]
    if cov:
        out.append(f"coverage, n={len(cov):<4}       " + "  ".join(
            f"{100 * sum(x[str(k)] for x in cov) / len(cov):5.1f}" for k in cuts))
        out.append(f"every provision, n={len(cov):<4} " + "  ".join(
            f"{100 * sum(1 for x in cov if x[str(k)] == 1) / len(cov):5.1f}" for k in cuts))
    inst = [c["instruments"] for c in real if c.get("instruments")]
    if inst:
        out.append(f"instruments, n={len(inst):<4}    " + "  ".join(
            f"{100 * sum(x[str(k)] for x in inst) / len(inst):5.1f}" for k in cuts))
    for lvl in sorted({c["level"] for c in real if c.get("level")}):
        rows = [c for c in real if c.get("level") == lvl]
        out.append(f"level {lvl}, n={len(rows):<4}        " + "  ".join(
            f"{100 * sum(1 for c in rows if c['rank'] and c['rank'] <= k) / len(rows):5.1f}"
            for k in cuts))
    return out


def _row(name: str, real: list[dict], ood: list[dict], cuts: tuple[int, ...]) -> str:
    n = max(len(real), 1)
    recall = "  ".join(
        f"{100 * sum(1 for c in real if c['rank'] and c['rank'] <= k) / n:5.1f}" for k in cuts
    )
    mrr = sum(c["rr"] for c in real) / n
    answered = [c for c in real if c.get("domain")]
    right = sum(1 for c in answered if c["domain"] == c["own"])
    # ! An off-topic question another corpus holds (`served_by`) is right when that
    # domain answers it: refusing it would be the wrong answer in unified mode.
    strict = [c for c in ood if not c.get("served_by")]
    elsewhere = [c for c in ood if c.get("served_by")]
    refused = sum(1 for c in strict if c["refused"])
    served = sum(1 for c in elsewhere if c.get("domain") in c["served_by"])
    return (f"{name:22} {len(real):5}  {recall}   {mrr:.3f}  {right:4}/{len(answered):<4}"
            f"       {refused}/{len(strict):<14}{served}/{len(elsewhere)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("corpus")
    parser.add_argument("--split", default="all")
    parser.add_argument("--label", default="run")
    parser.add_argument("--out", type=Path, default=ROOT / ".test" / "eval")
    parser.add_argument("--set", action="append", default=[], help="KEY=VALUE for the engine")
    parser.add_argument("--engine", help="score the engine running at this URL, started by someone else")
    parser.add_argument("--resume", action="store_true", help="keep the sets this label has scored: the SAME engine")
    args = parser.parse_args()
    if args.engine and args.set:
        sys.exit("--set starts an engine with a setting; --engine scores one already started")

    registry = json.loads((HERE / "corpora.json").read_text("utf-8"))["corpora"]
    if args.corpus not in registry:
        sys.exit(f"no corpus {args.corpus!r} in corpora.json · known: {sorted(registry)}")
    corpus = registry[args.corpus]
    ravel = Path(os.environ.get("RAVEL_ROOT", ROOT.parent / "Ravel"))
    bundle = ravel / corpus["bundle"]
    vocab = bundle / "corpus.bm25.json"
    if not vocab.is_file():
        sys.exit(f"{vocab}: no vocabulary · build the bundle with `ravel build` first")
    db = corpus["db"]
    password = _password()

    if not args.engine:
        _database(db)
    # ! A domain is (database, schema) (`SCALING.md` §4). Unified mode names a schema; the
    # connection's search path reaches it, `public` after it for the extensions' types.
    schema = db.get("schema")
    # ! `domains` serves every domain a file in config/ lists, one engine over all of
    # them; the schema is then only the harness's, to resolve this question set's labels.
    domains = corpus.get("domains")
    engine_options = f"?options=-csearch_path%3D{schema},public" if schema and not domains else ""
    harness_options = f" options='-c search_path={schema},public'" if schema else ""
    engine_env = dict(
        os.environ,
        DATABASE_URL=(
            f"postgres://{db['user']}:{password}@host.docker.internal:{db['port']}/{db['name']}"
            f"{engine_options}"
        ),
        VOCAB_DIR=str(bundle),
        BM25_VOCAB="/vocab/corpus.bm25.json",
        ALGORITHMS_PATH=f"/cfg/{corpus['algorithms']}",
        **(
            {
                "DOMAINS_FILE": f"/cfg/{domains}",
                "BUNDLES_DIR": str(ravel / "work"),
                # ! The engine as served: a question about a country no domain covers is
                # refused (`FAILURE_MODES.md` §4). Set JURISDICTIONS_FILE= to measure without.
                "JURISDICTIONS_FILE": "/cfg/jurisdictions.json",
                # The languages a query is told in; the bonus stays 0 unless `--set`.
                "LANGUAGES_FILE": "/cfg/languages.json",
            }
            if domains
            else {}
        ),
        **corpus.get("engine", {}),
    )
    # ! `--set` last, as an update: as `**` expansions into one `dict()`, a knob the set or
    # the harness already names (`CLUSTERS_PROBED`, `DOMAINS_FILE`) was a TypeError, ✗ an
    # override (2026-12-12).
    engine_env.update(s.split("=", 1) for s in args.set)
    engine_url = (args.engine or "http://127.0.0.1:8081").rstrip("/")
    if args.engine:
        _running(engine_url)
    else:
        _engine(engine_env)
    # ! As many questions in flight as the engine serves at once: Recall is the same at any
    # number (`e2e.replies`), and a run of 1,444 questions one at a time took 95 min.
    # EVAL_CLIENTS in the shell overrides it; 1 gives the old one-at-a-time run.
    clients = os.environ.get("EVAL_CLIENTS") or engine_env.get("MAX_CONCURRENCY") or "1"

    args.out.mkdir(parents=True, exist_ok=True)
    stem = args.out / f"{args.corpus}_{args.label}"
    # ! `sets`: every corpus's questions through this ONE engine (`DOMAINS_FILE`), each
    # scored against its own schema, then reported together. Vera is one engine over many
    # corpora in many languages; this is the measurement of that, ✗ of each alone.
    if corpus.get("sets"):
        base = dict(os.environ, VERA_HTTP=engine_url, EVAL_CLIENTS=clients)
        parts, failed = [], 0
        for entry in corpus["sets"]:
            part = registry[entry["corpus"]]
            part_stem = args.out / f"{args.corpus}_{args.label}.{entry['corpus']}"
            # A set's cases are written when it is done, so a stopped run goes on after them.
            if args.resume and Path(f"{part_stem}.cases.json").is_file():
                parts.append((entry["corpus"], part_stem))
                continue
            code = _score(part_stem, part, entry.get("split", "all"), base, ravel, password)
            failed += 1 if code and not Path(f"{part_stem}.cases.json").is_file() else 0
            parts.append((entry["corpus"], part_stem))
        report = _aggregate(parts)
        Path(f"{stem}.txt").write_text(report + "\n", "utf-8")
        print(report)
        sys.exit(1 if failed else 0)
    harness_env = dict(
        os.environ,
        BM25_VOCAB=str(vocab),
        VERA_HTTP=engine_url,
        EVAL_CLIENTS=clients,
        DATABASE_URL=(
            f"host=127.0.0.1 port={db['port']} dbname={db['name']} user={db['user']} "
            f"password={password}{harness_options}"
        ),
        # ! The fresh split is its own file (`e2e._queries_file`): read through `queries`,
        # `--split fresh` found no fresh case in it and scored nothing.
        EVAL_QUERIES=corpus["fresh_queries"] if args.split == "fresh" else corpus["queries"],
        EVAL_SPLIT=args.split,
        EVAL_CASES_OUT=f"{stem}.cases.json",
    )
    with open(f"{stem}.txt", "w", encoding="utf-8") as summary:
        done = subprocess.run(
            [sys.executable, "-X", "utf8", str(HERE / "harness" / "e2e.py")],
            cwd=ROOT,
            env=harness_env,
            stdout=summary,
            stderr=subprocess.STDOUT,
            check=False,
        )
    print(Path(f"{stem}.txt").read_text("utf-8")[-2500:])
    sys.exit(done.returncode)


if __name__ == "__main__":
    main()
