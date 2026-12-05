"""General JSON structured-output tasks: parse, validate, canonicalise, score, reward.

Supports a stdlib subset of JSON Schema matching vLLM structured outputs:
types ``object``, ``array``, ``string``, ``number``, ``integer``, ``boolean``, ``null``;
keywords ``enum``, ``required``, ``properties``, ``additionalProperties``, ``items``,
``minLength`` (plus metadata keys ``$schema``, ``title``, ``description``).

* valid: one JSON value matching the schema (only surrounding whitespace forgiven;
  non-finite numbers ``NaN``/``Infinity`` rejected).
* exact match: canonical JSON with arrays compared as multisets; string values without an
  ``enum`` compare case- and whitespace-insensitively, enum strings compare exact.
* field F1: units are ``(path, value)`` for scalars and ``(path, canonical_element)`` for
  array elements, so an item's fields must match together.
* grounded: string values without an ``enum`` occur in the input text.

Stdlib only (it runs inside Kaggle and Modal containers).
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter

_WS = re.compile(r"\s+")

SCHEMA_TYPES = {"object", "array", "string", "number", "integer", "boolean", "null"}
SCHEMA_KEYS = {
    "type", "properties", "required", "additionalProperties", "items",
    "enum", "minLength", "$schema", "title", "description",
}


def norm(value: str) -> str:
    """Free string values compare case- and whitespace-insensitively."""
    return _WS.sub(" ", value).strip().lower()


def _reject_constant(token: str) -> None:
    raise ValueError(f"non-standard JSON constant {token!r}")


def validate_schema(schema: dict) -> dict:
    """Validate that ``schema`` uses only the supported JSON Schema subset."""
    if not isinstance(schema, dict):
        raise ValueError("schema must be a JSON object")
    unknown = set(schema) - SCHEMA_KEYS
    if unknown:
        raise ValueError(f"unsupported JSON Schema keyword(s): {sorted(unknown)}")
    if "type" in schema:
        t = schema["type"]
        ts = t if isinstance(t, list) else [t]
        if not ts or not all(isinstance(x, str) and x in SCHEMA_TYPES for x in ts):
            raise ValueError(f"unsupported schema type {t!r}; choose from {sorted(SCHEMA_TYPES)}")
    if "properties" in schema:
        props = schema["properties"]
        if not isinstance(props, dict):
            raise ValueError("schema 'properties' must be an object")
        for k, v in props.items():
            if not isinstance(k, str):
                raise ValueError("schema property names must be strings")
            validate_schema(v)
    if "required" in schema:
        req = schema["required"]
        if not isinstance(req, list) or not all(isinstance(k, str) for k in req):
            raise ValueError("schema 'required' must be a list of strings")
    if "additionalProperties" in schema and not isinstance(schema["additionalProperties"], bool):
        raise ValueError("schema 'additionalProperties' must be a boolean")
    if "items" in schema:
        validate_schema(schema["items"])
    if "enum" in schema:
        enum = schema["enum"]
        if not isinstance(enum, list) or not enum:
            raise ValueError("schema 'enum' must be a non-empty list")
    if "minLength" in schema:
        ml = schema["minLength"]
        if isinstance(ml, bool) or not isinstance(ml, int) or ml < 0:
            raise ValueError("schema 'minLength' must be a non-negative integer")
    return schema


def _matches_type(val, t: str) -> bool:
    if t == "null":
        return val is None
    if t == "boolean":
        return isinstance(val, bool)
    if t == "integer":
        return isinstance(val, int) and not isinstance(val, bool)
    if t == "number":
        return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)
    if t == "string":
        return isinstance(val, str)
    if t == "array":
        return isinstance(val, list)
    if t == "object":
        return isinstance(val, dict)
    return False


def _enum_equal(a, b) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    return type(a) is type(b) and a == b


def _validate_value(val, schema: dict) -> bool:
    if "enum" in schema and not any(_enum_equal(val, e) for e in schema["enum"]):
        return False
    if "type" in schema:
        t = schema["type"]
        allowed = t if isinstance(t, list) else [t]
        if not any(_matches_type(val, x) for x in allowed):
            return False
    if isinstance(val, str) and "minLength" in schema:
        if len(val) < schema["minLength"]:
            return False
    if isinstance(val, list) and "items" in schema:
        item_s = schema["items"]
        if not all(_validate_value(el, item_s) for el in val):
            return False
    if isinstance(val, dict):
        props = schema.get("properties", {})
        for req in schema.get("required", ()):
            if req not in val:
                return False
        if schema.get("additionalProperties") is False:
            if any(k not in props for k in val):
                return False
        for k, v in val.items():
            if k in props and not _validate_value(v, props[k]):
                return False
    return True


def parse(raw, schema: dict | None = None):
    """Return the parsed value if ``raw`` is valid JSON (and matches ``schema`` if given), else None."""
    if raw is None:
        return None
    try:
        obj = json.loads(str(raw).strip(), parse_constant=_reject_constant)
    except (json.JSONDecodeError, ValueError):
        return None
    if schema is None:
        return obj if isinstance(obj, dict) else None
    return obj if _validate_value(obj, schema) else None


def _canonical_val(val, schema: dict | None = None):
    s = schema or {}
    if "enum" in s:
        return val
    if isinstance(val, str):
        return norm(val)
    if isinstance(val, bool) or val is None:
        return val
    if isinstance(val, float):
        return int(val) if math.isfinite(val) and val.is_integer() else val  # 1.0 and 1 are the same number
    if isinstance(val, int):
        return val
    if isinstance(val, dict):
        props = s.get("properties", {})
        return {k: _canonical_val(val[k], props.get(k)) for k in sorted(val)}
    if isinstance(val, list):
        item_s = s.get("items")
        items = [_canonical_val(el, item_s) for el in val]
        items.sort(key=lambda x: json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=False))
        return items
    return val


def canonical(obj, schema: dict | None = None) -> str:
    """Canonical JSON string with arrays sorted as multisets and non-enum strings normalised."""
    return json.dumps(_canonical_val(obj, schema), sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def to_json(obj) -> str:
    """The exact JSON string a model is trained to emit."""
    return json.dumps(obj, ensure_ascii=False)


def exact_match(pred, ref, schema: dict | None = None) -> bool:
    return pred is not None and canonical(pred, schema) == canonical(ref, schema)


def _units(val, schema: dict | None = None, path: str = "") -> list[tuple[str, str]]:
    """Field-F1 units: ``(path, canonical_scalar)`` for scalars, ``(path, canonical_elem)`` for array items."""
    s = schema or {}
    if isinstance(val, dict):
        props = s.get("properties", {})
        out: list[tuple[str, str]] = []
        for k in sorted(val):
            cp = f"{path}.{k}" if path else k
            out.extend(_units(val[k], props.get(k), cp))
        return out
    if isinstance(val, list):
        item_s = s.get("items")
        return [(path, canonical(el, item_s)) for el in val]
    return [(path, canonical(val, s))]


def field_counts(pred, ref, schema: dict | None = None) -> tuple[int, int, int]:
    """(true positives, predicted, reference) over the field-unit multisets."""
    r = Counter(_units(ref, schema))
    if pred is None:
        return 0, 0, sum(r.values())
    p = Counter(_units(pred, schema))
    return sum((p & r).values()), sum(p.values()), sum(r.values())


def field_f1(pred, ref, schema: dict | None = None) -> float:
    tp, n_p, n_r = field_counts(pred, ref, schema)
    if n_p == 0 and n_r == 0:
        return 1.0 if pred is not None else 0.0
    return 2 * tp / (n_p + n_r)


def _free_strings(val, schema: dict | None = None) -> list[str]:
    """String values in ``val`` whose schema node does not define ``enum``."""
    s = schema or {}
    if "enum" in s:
        return []
    if isinstance(val, str):
        return [val]
    if isinstance(val, dict):
        props = s.get("properties", {})
        return [x for k, v in val.items() for x in _free_strings(v, props.get(k))]
    if isinstance(val, list):
        item_s = s.get("items")
        return [x for el in val for x in _free_strings(el, item_s)]
    return []


def grounded(obj, text: str, schema: dict | None = None) -> float:
    """Fraction of non-enum string values that occur in ``text`` (1.0 when there are none)."""
    vals = _free_strings(obj, schema)
    if not vals:
        return 1.0
    t = norm(text)
    return sum(norm(v) in t for v in vals) / len(vals)


def reward(raw, ref, text: str, schema: dict) -> float:
    """GRPO reward in [0, 1] against a reference JSON value (teacher's output, never golden).

    0 for an invalid output; otherwise 0.1 for validity + 0.9 * field_f1 * groundedness.
    """
    pred = parse(raw, schema)
    if pred is None:
        return 0.0
    return 0.1 + 0.9 * field_f1(pred, ref, schema) * grounded(pred, text, schema)


def summary(golds: list, preds: list, texts: list[str], schema: dict | None = None) -> dict:
    """JSON-task metrics for one system over a split."""
    n = len(golds)
    tp = n_p = n_r = 0
    for p, g in zip(preds, golds):
        a, b, c = field_counts(p, g, schema)
        tp, n_p, n_r = tp + a, n_p + b, n_r + c
    valid = [p for p in preds if p is not None]
    return {
        "exact_match": sum(exact_match(p, g, schema) for p, g in zip(preds, golds)) / n if n else 0.0,
        "field_precision": tp / n_p if n_p else 0.0,
        "field_recall": tp / n_r if n_r else 0.0,
        "field_f1": 2 * tp / (n_p + n_r) if n_p + n_r else 0.0,
        "validity_rate": len(valid) / n if n else 0.0,
        "grounded_rate": (sum(grounded(p, t, schema) for p, t in zip(preds, texts) if p is not None) / len(valid))
        if valid else 0.0,
    }
