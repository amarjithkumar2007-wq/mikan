"""Golden set from logs: sample the items to verify, then review each logged answer (accept or fix).

Golden labels are verified, never teacher outputs: a logged reply becomes a golden label only after a person
accepts it or writes the right answer. The sample size comes from ``mikan.eval.power.required_n`` and the
sample is stratified by the logged answer, so rare labels are represented in proportion.

Review decisions are appended to ``review.jsonl`` one at a time, so a review can stop and resume.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

from .. import frames as fr
from .. import jsontask as jt
from ..eval.power import min_detectable_margin, required_n
from ..intake.logs import normalize_text

INVALID = "<invalid>"


def stratum(output: str, kind: str, schema: dict) -> str:
    if kind == "frames":
        f = fr.parse(output, schema["intents"], schema["slot_types"])
        return f["intent"] if f else INVALID
    if kind == "json":
        obj = jt.parse(output, schema)
        if obj is None:
            return INVALID
        props = schema.get("properties", {})
        for k in sorted(props):
            if "enum" in props[k] and k in obj:
                return f"{k}={obj[k]}"
        for k in sorted(props):
            if isinstance(obj.get(k), list):
                return f"{k}:nonempty" if obj[k] else f"{k}:empty"
        return "valid"
    out = output.strip()
    return out if out in schema["labels"] else INVALID


def sample_size(disagreement: float, delta: float, true_diff: float, power: float, confidence: float,
                available: int, max_share: float) -> dict:
    """Required golden size, capped at ``max_share`` of the items (the rest are needed for training)."""
    need = required_n(disagreement, delta, true_diff, power, confidence)
    cap = int(available * max_share)
    n = min(need, cap)
    return {"required": need, "n": n, "capped": need > cap, "available": available,
            "disagreement_assumed": disagreement, "true_diff_assumed": true_diff,
            "min_detectable_margin": min_detectable_margin(n, disagreement, power, confidence) if n else None}


def stratified_sample(records: list[dict], n: int, key, seed: int = 0) -> list[dict]:
    """``n`` records, allocated to strata in proportion (largest remainder), seeded order within each."""
    if n >= len(records):
        return list(records)
    strata: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        strata[key(r)].append(r)
    total = len(records)
    quotas = {k: n * len(v) / total for k, v in strata.items()}
    alloc = {k: int(q) for k, q in quotas.items()}
    for k in sorted(quotas, key=lambda k: (-(quotas[k] - alloc[k]), k))[: n - sum(alloc.values())]:
        alloc[k] += 1
    rng = random.Random(seed)
    chosen = []
    for k in sorted(strata):
        items = sorted(strata[k], key=lambda r: r["id"])
        rng.shuffle(items)
        chosen += items[: alloc[k]]
    return sorted(chosen, key=lambda r: r["id"])


# --- review --------------------------------------------------------------------------------------------

def read_jsonl(path: Path) -> list[dict]:
    if not Path(path).exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def check_answer(answer: str, kind: str, schema: dict) -> dict | str | None:
    """The answer as a gold value (label string, frame dict, or JSON value), or None if outside the schema."""
    if kind == "frames":
        return fr.parse(answer, schema["intents"], schema["slot_types"])
    if kind == "json":
        return jt.parse(answer, schema)
    a = answer.strip()
    return a if a in schema["labels"] else None


def same_answer(api_output: str, gold, kind: str, schema: dict) -> bool:
    api = check_answer(api_output, kind, schema)
    if api is None:
        return False
    if kind == "frames":
        return fr.exact_match(api, gold)
    if kind == "json":
        return jt.exact_match(api, gold, schema)
    return api == gold


def load_reference(path: Path, kind: str, schema: dict) -> dict[str, object]:
    """A reference answer file for scripted review: ``{"text", "label"|"frame"|"json"}`` lines,
    keyed by normalised text."""
    ref: dict[str, object] = {}
    for r in read_jsonl(path):
        raw = json.dumps(r["frame"]) if kind == "frames" else json.dumps(r["json"]) if kind == "json" else r["label"]
        gold = check_answer(raw, kind, schema)
        if gold is None:
            raise ValueError(f"{path}: reference answer for {r['text']!r} is outside the task schema")
        ref[normalize_text(r["text"])] = gold
    return ref


def decide_from_reference(item: dict, ref: dict, kind: str, schema: dict) -> dict:
    gold = ref.get(normalize_text(item["text"]))
    if gold is None:
        return {"id": item["id"], "decision": "skipped", "reason": "no reference answer"}
    accepted = same_answer(item["output"], gold, kind, schema)
    return {"id": item["id"], "decision": "accepted" if accepted else "fixed", "gold": gold}


def _show(item: dict, i: int, n: int, kind: str, schema: dict) -> None:
    valid = check_answer(item["output"], kind, schema) is not None
    print(f"\n[{i}/{n}] {item['id']}")
    print(f"  input : {item['text']}")
    print(f"  answer: {item['output'].strip()}" + ("" if valid else "   (outside the schema)"))


def ask(item: dict, i: int, n: int, kind: str, schema: dict, read=input) -> dict | None:
    """One interactive decision; None means quit (progress so far is kept)."""
    _show(item, i, n, kind, schema)
    hint = "frame JSON" if kind == "frames" else "JSON" if kind == "json" else "the correct label"
    while True:
        cmd = read(f"  [Enter] accept · type {hint} to fix · s skip · q quit > ").strip()
        if cmd == "q":
            return None
        if cmd == "s":
            return {"id": item["id"], "decision": "skipped", "reason": "reviewer"}
        if cmd == "":
            gold = check_answer(item["output"], kind, schema)
            if gold is None:
                print("  the answer is outside the schema, so it cannot be accepted; type a fix or skip")
                continue
            return {"id": item["id"], "decision": "accepted", "gold": gold}
        gold = check_answer(cmd, kind, schema)
        if gold is None:
            if kind == "labels":
                close = [lab for lab in schema["labels"] if cmd.lower() in lab.lower()][:8]
                print("  not a label" + (f"; did you mean: {', '.join(close)}" if close else ""))
            else:
                print(f"  not valid {kind} for this schema")
            continue
        return {"id": item["id"], "decision": "fixed", "gold": gold}


def review(candidates: list[dict], review_path: Path, kind: str, schema: dict, reference: dict | None = None,
           read=input, reviewer: str = "human") -> dict:
    """Decide every candidate not yet in ``review_path``; returns counts. Stops early on quit."""
    done = {r["id"] for r in read_jsonl(review_path)}
    todo = [c for c in candidates if c["id"] not in done]
    review_path.parent.mkdir(parents=True, exist_ok=True)
    with open(review_path, "a", encoding="utf-8") as f:
        for i, item in enumerate(todo, len(done) + 1):
            d = decide_from_reference(item, reference, kind, schema) if reference is not None \
                else ask(item, i, len(candidates), kind, schema, read)
            if d is None:
                break
            d["reviewer"] = reviewer
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
            f.flush()
    return review_counts(candidates, review_path)


def review_counts(candidates: list[dict], review_path: Path) -> dict:
    decisions = {r["id"]: r for r in read_jsonl(review_path)}
    counts = {"candidates": len(candidates), "accepted": 0, "fixed": 0, "skipped": 0}
    for c in candidates:
        d = decisions.get(c["id"])
        if d is not None:
            counts[d["decision"]] += 1
    counts["pending"] = counts["candidates"] - counts["accepted"] - counts["fixed"] - counts["skipped"]
    return counts
