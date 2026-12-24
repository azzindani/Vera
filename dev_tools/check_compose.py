"""The 2 vCPU stack must state every engine setting `docker-compose.yml` gives a value.

    python dev_tools/check_compose.py

`docker-compose.std-2cpu.yml` is a file of its own, so a setting it leaves out falls to the engine's built-in
default, ✗ to the one `docker-compose.yml` serves. `DENSE_WEIGHT` did, 2026-12-24: built in it is 0, served it is 2.0,
and the dense arm counted for nothing in the ranking. The human set read 71.8% @25, ✗ 86.7, and nothing failed.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def served(text: str) -> dict[str, str]:
    """The engine settings `docker-compose.yml` forwards with a default that is not empty."""
    return dict(re.findall(r"^\s+([A-Z][A-Z0-9_]*): \$\{\1:-([^}]+)\}", text, re.MULTILINE))


def stated(text: str) -> set[str]:
    return set(re.findall(r"^\s+([A-Z][A-Z0-9_]*):", text, re.MULTILINE))


def engine(text: str) -> str:
    """The `engine` service's block."""
    found = re.search(r"^  engine:\n(?:(?:    .*|\s*)\n)+", text, re.MULTILINE)
    if not found:
        raise SystemExit("no engine service")
    return found.group(0)


def missing(base: str, other: str) -> dict[str, str]:
    have = stated(engine(other))
    return {k: v for k, v in served(engine(base)).items() if k not in have}


def main() -> int:
    base, other = ((ROOT / f).read_text("utf-8") for f in ("docker-compose.yml", "docker-compose.std-2cpu.yml"))
    lacks = missing(base, other)
    for k, v in lacks.items():
        print(f"docker-compose.std-2cpu.yml does not state {k} (docker-compose.yml: {v})")
    if not lacks:
        print(f"compose: all {len(served(engine(base)))} engine settings stated")
    return 1 if lacks else 0


if __name__ == "__main__":
    sys.exit(main())
