"""Contract fixtures for the Python and Go scrubbers.

    uv run python -m mikan.scrub.fixtures

Writes inputs and what the Python regex backend makes of them to ``router/internal/scrub/testdata/scrub.json``. The
Go tests check that the router's scrubber gives the same, ``tests/test_monitor.py`` that the file is current.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from . import Scrubber

PATH = Path("router/internal/scrub/testdata/scrub.json")

_PII = ["4111 1111 1111 1111", "4111111111111111", "5555-5555-5555-4444", "+44 20 7946 0958", "(415) 555-2671",
        "415-555-2671", "+919855637248", "123-45-6789", "192.168.10.4", "a.b@x.co.uk", "bob@example.com",
        "GB82 WEST 1234 5698 7654 32", "DE89370400440532013000", "\uff14\uff11\uff15-555-2671"]
_OTHER = ["12", "10am", "2026-12-07", "x", "_", "-", ".", ", ", "/", "\u00e9", "\u30ab\u30fc\u30c9", "card", "("]
_GAPS = ["", "", " ", " ", ",", "-", "."]
_OUTPUTS = [
    '{"intent": "x", "slots": [{"type": "email", "value": "bob@example.com"}]}',
    '{"intent": "x"} contact bob@example.com',
    '{"a": "bob@example.com"} {"b": "call 415-555-2671"}',
    '["415-555-2671", 5, null, {"k": ["a <b> & 192.168.10.4"]}]',
    '{"intent": "x", "slots": []}',
    '{"value": "bob\\u0040example.com"}',
    '{"cut off": "bob@example.com',
    "refund",
    "\"bob@example.com\"",
]


def build() -> dict:
    rng = random.Random(0)
    texts = {a + b + c for a in _PII for b in _GAPS for c in ("", "12", "x", "_")}
    for _ in range(400):
        texts.add("".join(rng.choice(_PII + _OTHER) + rng.choice(_GAPS) for _ in range(rng.randint(2, 4))))
    s = Scrubber("regex")
    return {"text": [[t, s.scrub(t)] for t in sorted(texts)],
            "output": [[t, s.scrub_output(t, Counter())] for t in _OUTPUTS]}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=PATH)
    args = p.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(build(), indent=0) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
