"""Infer a task from logged replies: a label set or a frame schema, and a draft ``tasks/<name>.yaml``.

The draft is only a proposal. The user checks the inferred label list(s), sets ``delta``, and only then is
the config frozen (``mikan.distil.workspace``). Anything other than a label or a frame is reported as not
supported yet rather than forced into one of them.
"""

from __future__ import annotations

import json
from collections import Counter

from .. import frames as fr

FRAME_SHARE = 0.9       # share of replies that must parse as frames for a frames task
LABEL_MAX_CHARS = 100   # a label is one short line
LABEL_MAX_DISTINCT = 1000
LABEL_MAX_RATIO = 0.5   # distinct replies / replies; free text is nearly all distinct


def infer(outputs: list[str]) -> dict:
    """``{"kind": "frames"|"labels"|"unsupported", ...}`` with the schema and counts behind the decision."""
    n = len(outputs)
    if n == 0:
        return {"kind": "unsupported", "reason": "no replies", "n": 0}
    parsed = [fr.parse(o) for o in outputs]
    frames = [p for p in parsed if p is not None]
    if len(frames) >= FRAME_SHARE * n:
        intents = Counter(f["intent"] for f in frames)
        types = Counter(s["type"] for f in frames for s in f["slots"])
        return {"kind": "frames", "n": n, "valid": len(frames), "invalid": n - len(frames),
                "intents": dict(sorted(intents.items())), "slot_types": dict(sorted(types.items()))}

    stripped = [o.strip() for o in outputs]
    counts = Counter(stripped)
    short = all(s and len(s) <= LABEL_MAX_CHARS and "\n" not in s for s in counts)
    if short and len(counts) <= LABEL_MAX_DISTINCT and len(counts) <= LABEL_MAX_RATIO * n:
        return {"kind": "labels", "n": n, "valid": n, "invalid": 0, "labels": dict(sorted(counts.items()))}

    looks_json = sum(_is_json_object(o) for o in outputs) >= FRAME_SHARE * n
    reason = ("JSON replies that are not {intent, slots} frames; general JSON tasks are planned (Phase 7)"
              if looks_json else "free-text replies (too many distinct or multi-line replies for a label set)")
    return {"kind": "unsupported", "reason": reason, "n": n, "distinct": len(counts)}


def _is_json_object(text: str) -> bool:
    try:
        return isinstance(json.loads(text), dict)
    except (json.JSONDecodeError, ValueError):
        return False


def rare(counts: dict[str, int], below: int = 3) -> list[str]:
    """Labels seen fewer than ``below`` times: worth a look, since a model can invent a label."""
    return sorted(k for k, v in counts.items() if v < below)


def draft_yaml(name: str, inferred: dict, n_calls: int, label_source: str, delta: float | None) -> str:
    """Text of the draft task config (paths relative to ``tasks/``)."""
    kind = inferred["kind"]
    if kind not in ("labels", "frames"):
        raise ValueError(f"cannot write a task config for kind {kind!r}")
    first = "labels" if kind == "labels" else "intents"
    lines = [
        f"# Task inferred by `mikan distil` from {n_calls} logged replies. Check the list(s) in data/{name}/,",
        "# set delta (the non-inferiority margin), then rerun `mikan distil`. The config is then frozen:",
        "# do not change it afterwards; reports record its SHA-256.",
        "",
        f"name: {name}",
    ]
    if kind == "frames":
        lines.append("kind: frames                # replies are JSON frames, scored by mikan.frames")
        lines.append("metric: accuracy            # = exact frame match")
    else:
        lines.append("metric: accuracy")
        lines.append("secondary_metrics: [macro_f1]")
    lines += [
        f"delta: {'null' if delta is None else delta}" + ("                 # SET ME: e.g. 0.02 for 2 points"
                                                         if delta is None else ""),
        "confidence: 0.95",
        "power: 0.8",
        "n_boot: 10000",
        "seed: 0",
        "",
        f"labels_file: ../data/{name}/{first}.txt",
    ]
    if kind == "frames":
        lines.append(f"slot_types_file: ../data/{name}/slot_types.txt")
    lines.append(f"label_source: {json.dumps(label_source)}")
    return "\n".join(lines) + "\n"
