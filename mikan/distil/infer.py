"""Infer a task from logged replies: a label set, a frame schema, or a JSON schema, and a draft ``tasks/<name>.yaml``.

The draft is only a proposal. The user checks the inferred label list(s) or schema, sets ``delta``, and
only then is the config frozen (``mikan.distil.workspace``). Anything else is reported as not supported yet.
"""

from __future__ import annotations

import json
from collections import Counter

from .. import frames as fr
from .. import jsontask as jt

FRAME_SHARE = 0.9       # share of replies that must parse as frames or JSON objects
LABEL_MAX_CHARS = 100   # a label is one short line
LABEL_MAX_DISTINCT = 1000
LABEL_MAX_RATIO = 0.5   # distinct replies / replies; free text is nearly all distinct
ENUM_MAX_DISTINCT = 100
ENUM_MAX_RATIO = 0.25


def _parse_json_object(text: str) -> dict | None:
    return jt.parse(text, None)


def _infer_node(values: list, path: str, enums_out: dict[str, dict[str, int]]) -> dict | None:
    if not values:
        return None
    if all(v is None for v in values):
        return {"type": "null"}
    if any(v is None for v in values):  # an optional field: infer from the values present, then allow null
        child = _infer_node([v for v in values if v is not None], path, enums_out)
        if child is None or "type" not in child or isinstance(child["type"], list):
            return None
        child = {**child, "type": [child["type"], "null"]}
        if "enum" in child:
            child["enum"] = [*child["enum"], None]
        return child
    if all(isinstance(v, bool) for v in values):
        return {"type": "boolean"}
    if all(isinstance(v, int) and not isinstance(v, bool) for v in values):
        return {"type": "integer"}
    if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values):
        return {"type": "number"}
    if all(isinstance(v, str) for v in values):
        counts = Counter(values)
        short = all(s and len(s) <= LABEL_MAX_CHARS and "\n" not in s for s in counts)
        if short and len(values) >= 6 and len(counts) <= ENUM_MAX_DISTINCT and len(counts) <= ENUM_MAX_RATIO * len(values):
            enums_out[path] = dict(sorted(counts.items()))
            return {"type": "string", "enum": sorted(counts)}
        return {"type": "string", "minLength": 1} if all(values) else {"type": "string"}
    if all(isinstance(v, list) for v in values):
        items = [el for lst in values for el in lst]
        if not items:
            return {"type": "array"}
        item_s = _infer_node(items, f"{path}[]" if path else "[]", enums_out)
        return {"type": "array", "items": item_s} if item_s is not None else None
    if all(isinstance(v, dict) for v in values):
        keys = sorted({k for d in values for k in d})
        if not keys:
            return None
        required = [k for k in keys if all(k in d for d in values)]
        props = {}
        for k in keys:
            cp = f"{path}.{k}" if path else k
            child = _infer_node([d[k] for d in values if k in d], cp, enums_out)
            if child is None:
                return None
            props[k] = child
        return {"type": "object", "properties": props, "required": required, "additionalProperties": False}
    return None


def infer(outputs: list[str]) -> dict:
    """``{"kind": "frames"|"labels"|"json"|"unsupported", ...}`` with the schema and counts behind the decision."""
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

    objs = [o for o in (_parse_json_object(x) for x in outputs) if o is not None]
    if len(objs) >= FRAME_SHARE * n:
        enums_out: dict[str, dict[str, int]] = {}
        schema = _infer_node(objs, "", enums_out)
        if schema is not None:
            jt.validate_schema(schema)
            valid = sum(jt.parse(o, schema) is not None for o in outputs)
            return {"kind": "json", "n": n, "valid": valid, "invalid": n - valid,
                    "schema": schema, "enums": enums_out}
        return {"kind": "unsupported", "reason": "JSON objects have inconsistent field types or are empty", "n": n,
                "distinct": len(counts)}

    return {"kind": "unsupported",
            "reason": "free-text replies (too many distinct or multi-line replies for a label set)",
            "n": n, "distinct": len(counts)}


def rare(counts: dict[str, int], below: int = 3) -> list[str]:
    """Labels seen fewer than ``below`` times: worth a look, since a model can invent a label."""
    return sorted(k for k, v in counts.items() if v < below)


def draft_yaml(name: str, inferred: dict, n_calls: int, label_source: str, delta: float | None) -> str:
    """Text of the draft task config (paths relative to ``tasks/``)."""
    kind = inferred["kind"]
    if kind not in ("labels", "frames", "json"):
        raise ValueError(f"cannot write a task config for kind {kind!r}")
    lines = [
        f"# Task inferred by `mikan distil` from {n_calls} logged replies. Check the schema/list(s) in data/{name}/,",
        "# set delta (the non-inferiority margin), then rerun `mikan distil`. The config is then frozen:",
        "# do not change it afterwards; reports record its SHA-256.",
        "",
        f"name: {name}",
    ]
    if kind == "frames":
        lines.append("kind: frames                # replies are JSON frames, scored by mikan.frames")
        lines.append("metric: accuracy            # = exact frame match")
    elif kind == "json":
        lines.append("kind: json                  # replies are JSON objects, scored by mikan.jsontask")
        lines.append("metric: accuracy            # = exact JSON match")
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
    ]
    if kind == "json":
        lines.append(f"schema_file: ../data/{name}/schema.json")
    else:
        first = "labels" if kind == "labels" else "intents"
        lines.append(f"labels_file: ../data/{name}/{first}.txt")
        if kind == "frames":
            lines.append(f"slot_types_file: ../data/{name}/slot_types.txt")
    lines.append(f"label_source: {json.dumps(label_source)}")
    return "\n".join(lines) + "\n"
