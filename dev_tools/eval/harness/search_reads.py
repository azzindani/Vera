"""What one search reads from the database, by table, by index and by domain.

    PGPASSWORD=... VERA_HTTP=http://127.0.0.1:8082 python -X utf8 dev_tools/eval/harness/search_reads.py ["question" ...]

Reads Postgres's own counters (`pg_statio_user_tables`, `_indexes`) before and after each question, and prints
the difference in MB. Efficiency is less work a search at the same recall, and this is the work: on a box whose
memory holds a tenth of the vectors, nearly every page counted here comes from the disk.

! A page is counted when it was not in `shared_buffers`; the kernel may still have had it. ! The counters are the
whole database's: run nothing else beside it. ! A question asked twice finds its pages cached: ask new ones.
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.request
from collections import Counter

MB = 8 / 1024  # a page is 8 KB
SETTLE = 12  # an idle connection reports its counters within 10 s
QUESTIONS = [
    "My landlord keeps the deposit three months after I left, what can I do?",
    "駅前の駐輪場で自転車を撤去されました。返してもらうのにお金はかかりますか？",
]
TABLES = """SELECT schemaname, relname, coalesce(heap_blks_read, 0),
                   coalesce(toast_blks_read, 0) + coalesce(tidx_blks_read, 0) FROM pg_statio_user_tables"""
INDEXES = "SELECT schemaname, relname, indexrelname, coalesce(idx_blks_read, 0) FROM pg_statio_user_indexes"


def spent(before: dict, after: dict) -> tuple[Counter, Counter]:
    """Pages read between two snapshots: by (table, part) over all domains, and by domain."""
    parts, domains = Counter(), Counter()
    for (schema, table, part), n in after.items():
        d = n - before.get((schema, table, part), 0)
        if d > 0:
            parts[table, part] += d
            domains[schema] += d
    return parts, domains


def snapshot(c) -> dict:
    d = {}
    for schema, table, heap, toast in c.execute(TABLES):
        d[schema, table, "table"], d[schema, table, "toast"] = heap, toast
    for schema, table, index, n in c.execute(INDEXES):
        d[schema, table, index] = n
    return d


def ask(url: str, question: str) -> tuple[float, bool]:
    call = {"name": "search_knowledge", "arguments": {"query": question}}
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": call}).encode()
    head = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
    t = time.monotonic()
    with urllib.request.urlopen(urllib.request.Request(url, body, head), timeout=90) as r:
        said = r.read().decode()
    return time.monotonic() - t, "at capacity" not in said


def main() -> None:
    import psycopg

    url = os.environ.get("VERA_HTTP", "http://127.0.0.1:8081").rstrip("/") + "/mcp"
    dsn = f"host=127.0.0.1 port={os.environ.get('EVAL_DB_PORT', '25432')} dbname=std user=vera"
    with psycopg.connect(dsn, password=os.environ["PGPASSWORD"], autocommit=True) as c:
        for q in sys.argv[1:] or QUESTIONS:
            before = snapshot(c)
            took, served = ask(url, q)
            time.sleep(SETTLE)
            parts, domains = spent(before, snapshot(c))
            total = sum(parts.values())
            print(f"\n{q[:60]} · {took:.1f} s · {total * MB:.0f} MB{'' if served else ' · REFUSED'}")
            for (table, part), n in parts.most_common(6):
                print(f"  {n * MB:7.0f} MB {n / total:6.1%}  {table} {part}")
            print("  by domain: " + ", ".join(f"{s} {n * MB:.0f}" for s, n in domains.most_common()))


if __name__ == "__main__":
    main()
