"""Choose the routing threshold on a calibration split, and evaluate student + fallback as one system.

Calibration uses only agreement with the upstream API (the teacher), so it needs no extra labels: the calibration
items can be logged calls. The system answers like the teacher wherever it escalates, so on calibration items its
disagreement with the teacher is the share of items that are kept *and* where the student differs from the teacher.
That share bounds how much worse the system can be than the teacher. The rule, fixed before calibration:

    keep as many calls on the student as possible, subject to
    system-teacher disagreement on the calibration items <= target   (default: delta / 2)

Every aggregate (``min``, ``mean``, ``sum``) is tried and the one that keeps the most calls wins; this choice, like
the threshold, is made on calibration items only. The golden set is then scored once, with the frozen route file.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from .. import frames as fr
from .. import jsontask as jt
from .rule import AGGREGATES, STUDENT, aggregate, decide, py_strip, valid


def same_answer(a: str, b: str, task: dict) -> bool:
    """Whether two raw answers would be scored identically (equal text, frames, or JSON)."""
    if py_strip(a) == py_strip(b):
        return True
    if task["kind"] == "frames":
        fa, fb = fr.parse(a), fr.parse(b)
        return fa is not None and fb is not None and fr.exact_match(fa, fb)
    if task["kind"] == "json":
        pa, pb = jt.parse(a, task["schema"]), jt.parse(b, task["schema"])
        return pa is not None and pb is not None and jt.exact_match(pa, pb, task["schema"])
    return False


def _index(rows: list[dict], key: str, name: str) -> dict[str, dict]:
    out = {}
    for r in rows:
        if r["id"] in out:
            raise ValueError(f"{name}: duplicate id {r['id']!r}")
        out[r["id"]] = r
    return out


def calibrate(scored: list[dict], teacher: list[dict], task: dict, target: float,
              aggregates: tuple[str, ...] = AGGREGATES) -> dict:
    """The route config: threshold and aggregate meeting ``target`` with the fewest escalations, plus curves."""
    t_by = _index(teacher, "pred", "teacher")
    missing = [r["id"] for r in scored if r["id"] not in t_by]
    if missing:
        raise ValueError(f"{len(missing)} calibration items have no teacher answer, e.g. {missing[:3]}")
    n = len(scored)
    if n == 0:
        raise ValueError("no calibration items")
    items = []
    for r in scored:
        ok = valid(r["pred"], task)
        items.append({"valid": ok, "differs": not same_answer(r["pred"], t_by[r["id"]]["pred"], task),
                      "lp": r["token_logprobs"]})
    student_disagreement = sum(i["differs"] for i in items) / n

    results = {}
    for how in aggregates:
        cand = sorted(((aggregate(i["lp"], how), i["differs"]) for i in items if i["valid"]), key=lambda x: -x[0])
        best = None
        kept = differs = 0
        curve = []
        j = 0
        while j < len(cand):  # one step per distinct score, so ties are kept or escalated together
            score = cand[j][0]
            while j < len(cand) and cand[j][0] == score:
                kept += 1
                differs += cand[j][1]
                j += 1
            if math.isinf(score):
                break
            curve.append({"threshold": score, "kept_share": kept / n, "disagreement": differs / n})
            if differs / n <= target:
                best = curve[-1]
        results[how] = {"best": best, "curve": _thin(curve)}

    feasible = {h: r for h, r in results.items() if r["best"] is not None}
    if not feasible:
        raise ValueError(f"no threshold keeps any call within disagreement {target}; the student cannot be routed")
    how = max(feasible, key=lambda h: (feasible[h]["best"]["kept_share"], -aggregates.index(h)))
    best = feasible[how]["best"]
    return {
        "aggregate": how, "threshold": best["threshold"], "target_disagreement": target,
        "calibration": {"n": n, "valid_share": sum(i["valid"] for i in items) / n,
                        "student_alone_disagreement": student_disagreement,
                        "kept_share": best["kept_share"], "escalated_share": 1 - best["kept_share"],
                        "system_disagreement": best["disagreement"]},
        "per_aggregate": {h: {"best": r["best"], "curve": r["curve"]} for h, r in results.items()},
    }


def _thin(curve: list[dict], points: int = 41) -> list[dict]:
    """The curve at evenly spaced kept shares, for reports (the full curve has one point per distinct score)."""
    if len(curve) <= points:
        return curve
    out, step = [], 1 / (points - 1)
    k = 0
    for c in curve:
        if c["kept_share"] >= k * step:
            out.append(c)
            k = int(c["kept_share"] / step) + 1
    if out[-1] is not curve[-1]:
        out.append(curve[-1])
    return out


def system_predictions(scored: list[dict], teacher: list[dict], task: dict, route: dict) -> tuple[list[dict], dict]:
    """The system's answer per item (student when kept, else the teacher's) and routing counts."""
    t_by = _index(teacher, "pred", "teacher")
    preds, kept, invalid = [], 0, 0
    for r in scored:
        d = decide(r["pred"], r["token_logprobs"], task, route["threshold"], route["aggregate"])
        invalid += not d["valid"]
        if d["route"] == STUDENT:
            kept += 1
            preds.append({"id": r["id"], "pred": r["pred"]})
        else:
            preds.append({"id": r["id"], "pred": t_by[r["id"]]["pred"]})
    n = len(scored)
    return preds, {"n": n, "kept": kept, "escalated": n - kept, "escalated_share": (n - kept) / n,
                   "student_invalid": invalid}


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_route(route: dict, path: Path, meta: dict) -> None:
    path = Path(path)
    if path.exists():
        raise ValueError(f"{path} exists: a route file is frozen once written (delete it only if golden has not "
                         "been scored with it)")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**route, **meta}, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def cost(escalated_share: float, student_cost: float | None, api_cost: float | None) -> dict | None:
    """Cost per 1k calls: the student answers every call first, the API only the escalated ones."""
    if student_cost is None or api_cost is None:
        return None
    system = student_cost + escalated_share * api_cost
    return {"student_per_1k": student_cost, "api_per_1k": api_cost, "system_per_1k": system,
            "system_vs_api": system / api_cost}
