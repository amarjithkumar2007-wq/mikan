"""Contract fixtures shared by the Python rule and the Go proxy.

    uv run python -m mikan.route.fixtures --out router/testdata

Each fixture is one case: the task schema, the route settings, a client request and the student's reply (content
and token log-probabilities). The expected result (bypass reason, student input, validity, score, route) is
computed here by ``mikan.route.rule``, so the fixtures always state what the evaluated rule does. Both test suites
read the same files: ``tests/test_route.py`` checks the committed fixtures equal a fresh generation, and the Go
tests check the proxy reproduces every expected value exactly (scores bit for bit).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from .rule import BYPASS, UPSTREAM, bypass_reason, decide, student_input

LABELS = {"kind": "labels", "labels": ["card_lost", "refund", "top_up"]}
FRAMES = {"kind": "frames", "intents": ["alarm_set", "play_music"], "slot_types": ["song_name", "time"]}
JSON_NER = {
    "kind": "json",
    "schema": {
        "type": "object",
        "properties": {
            "entities": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "type": {"type": "string", "enum": ["person", "location"]},
                        "text": {"type": "string", "minLength": 2},
                    },
                    "required": ["type", "text"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["entities"],
        "additionalProperties": False,
    },
}
JSON_TYPES = {
    "kind": "json",
    "schema": {
        "type": "object",
        "properties": {
            "count": {"type": "integer"},
            "score": {"type": "number"},
            "ok": {"type": "boolean"},
            "note": {"type": ["string", "null"]},
        },
        "required": ["count", "score", "ok"],
        "additionalProperties": False,
    },
}
# what `mikan distil` infers for an optional enum field (values seen in the logs, plus null)
JSON_ENUM_NULL = {
    "kind": "json",
    "schema": {
        "type": "object",
        "properties": {"type": {"type": ["string", "null"], "enum": ["a", "b", None]}},
        "required": ["type"],
        "additionalProperties": False,
    },
}
SYSTEM = "You classify customer messages into exactly one intent.\n\nIntents:\n- card_lost\n- refund\n- top_up"


def req(text="where is my refund", **extra) -> dict:
    return {"model": "api-model", "messages": [{"role": "system", "content": SYSTEM},
                                               {"role": "user", "content": text}], **extra}


def frame(intent="alarm_set", slots=(("time", "nine am"),), **extra) -> str:
    return json.dumps({"intent": intent, "slots": [{"type": t, "value": v} for t, v in slots], **extra})


SUM_PARTS = [-0.1, -0.2, -0.3, -0.05]
# Float sums depend on the algorithm: the correctly rounded sum (math.fsum, and Python 3.12+'s built-in sum()) is
# exactly -0.65 here, the rule sums left to right (-0.6500000000000001), as the Go proxy must. One case sits at each
# value. math.fsum, not sum(), so the fixtures are the same on every Python version.
LEFT_TO_RIGHT = 0.0
for _x in SUM_PARTS:
    LEFT_TO_RIGHT += _x


def cases() -> list[dict]:
    hi = [-0.001, -0.002]
    c = [
        # labels: score and threshold
        ("labels-confident", LABELS, "min", -0.05, req(), "refund", hi),
        ("labels-unsure", LABELS, "min", -0.05, req(), "refund", [-0.001, -0.9]),
        ("labels-score-equals-threshold", LABELS, "min", -0.25, req(), "refund", [-0.1, -0.25]),
        ("labels-mean", LABELS, "mean", -0.1, req(), "top_up", [-0.05, -0.12]),
        ("labels-sum-below-compensated-sum", LABELS, "sum", math.fsum(SUM_PARTS), req(), "card_lost", SUM_PARTS),
        ("labels-sum-at-left-to-right-sum", LABELS, "sum", LEFT_TO_RIGHT, req(), "card_lost", SUM_PARTS),
        ("labels-no-tokens", LABELS, "min", -1.0, req(), "refund", []),
        # labels: validity
        ("labels-not-a-label", LABELS, "min", -0.05, req(), "refunds", hi),
        ("labels-wrong-case", LABELS, "min", -0.05, req(), "Refund", hi),
        ("labels-surrounding-whitespace", LABELS, "min", -0.05, req(), " refund\n", hi),
        ("labels-python-only-whitespace", LABELS, "min", -0.05, req(), "\x1frefund\x1c", hi),
        ("labels-nbsp", LABELS, "min", -0.05, req(), " refund ", hi),
        ("labels-two-lines-first-kept", LABELS, "min", -0.05, req(), "refund\ntop_up", hi),
        ("labels-blank-first-line", LABELS, "min", -0.05, req(), "\n\nrefund", hi),
        ("frames-two-lines-whole", FRAMES, "min", -0.05, req(), '{"intent": "alarm_set",\n "slots": []}', hi),
        # frames: validity
        ("frames-valid", FRAMES, "min", -0.05, req("wake me at nine am"), frame(), hi),
        ("frames-no-slots", FRAMES, "min", -0.05, req("play something"), frame("play_music", ()), hi),
        ("frames-unknown-intent", FRAMES, "min", -0.05, req(), frame("alarm_remove"), hi),
        ("frames-unknown-slot-type", FRAMES, "min", -0.05, req(), frame(slots=(("date", "monday"),)), hi),
        ("frames-extra-key", FRAMES, "min", -0.05, req(), frame(extra=1), hi),
        ("frames-blank-value", FRAMES, "min", -0.05, req(), frame(slots=(("time", " \t"),)), hi),
        ("frames-slot-extra-key", FRAMES, "min", -0.05, req(),
         '{"intent": "alarm_set", "slots": [{"type": "time", "value": "9", "x": 1}]}', hi),
        ("frames-trailing-garbage", FRAMES, "min", -0.05, req(), frame() + " ok", hi),
        ("frames-extra-closing-brace", FRAMES, "min", -0.05, req(), frame() + "}", hi),
        ("frames-two-objects", FRAMES, "min", -0.05, req(), frame() + frame(), hi),
        ("frames-slots-null", FRAMES, "min", -0.05, req(), '{"intent": "alarm_set", "slots": null}', hi),
        ("frames-intent-null", FRAMES, "min", -0.05, req(), '{"intent": null, "slots": []}', hi),
        ("frames-nan-value", FRAMES, "min", -0.05, req(), '{"intent": "alarm_set", "slots": NaN}', hi),
        ("frames-duplicate-key-last-wins", FRAMES, "min", -0.05, req(),
         '{"intent": "nope", "intent": "alarm_set", "slots": []}', hi),
        ("frames-slots-not-list", FRAMES, "min", -0.05, req(), '{"intent": "alarm_set", "slots": {}}', hi),
        ("frames-intent-not-string", FRAMES, "min", -0.05, req(), '{"intent": 3, "slots": []}', hi),
        ("frames-top-level-array", FRAMES, "min", -0.05, req(), "[]", hi),
        ("frames-unicode-escape", FRAMES, "min", -0.05, req(), '{"intent": "play_music", "slots": '
         '[{"type": "song_name", "value": "caf\\u00e9"}]}', hi),
        ("frames-utf8", FRAMES, "min", -0.05, req(), frame("play_music", (("song_name", "café 東京"),)), hi),
        ("frames-whitespace-around", FRAMES, "min", -0.05, req(), "\n " + frame() + "  ", hi),
        ("frames-not-json", FRAMES, "min", -0.05, req(), "alarm_set", hi),
        # json: validity
        ("json-valid", JSON_NER, "min", -0.05, req("Alice in Paris"),
         '{"entities": [{"type": "person", "text": "Alice"}, {"type": "location", "text": "Paris"}]}', hi),
        ("json-empty-array", JSON_NER, "min", -0.05, req("nothing"), '{"entities": []}', hi),
        ("json-two-lines-whole", JSON_NER, "min", -0.05, req("nothing"), '{"entities":\n []}', hi),
        ("json-unknown-enum", JSON_NER, "min", -0.05, req("Alice"),
         '{"entities": [{"type": "org", "text": "Alice"}]}', hi),
        ("json-min-length-fail", JSON_NER, "min", -0.05, req("A"),
         '{"entities": [{"type": "person", "text": "A"}]}', hi),
        ("json-min-length-utf8-runes", JSON_NER, "min", -0.05, req("€"),
         '{"entities": [{"type": "location", "text": "€"}]}', hi),  # 3 UTF-8 bytes, 1 Unicode rune (< 2)
        ("json-extra-property", JSON_NER, "min", -0.05, req("nothing"), '{"entities": [], "extra": 1}', hi),
        ("json-missing-required", JSON_NER, "min", -0.05, req("nothing"), '{}', hi),
        ("json-trailing-garbage", JSON_NER, "min", -0.05, req("nothing"), '{"entities": []} ok', hi),
        ("json-nan-rejected", JSON_TYPES, "min", -0.05, req(), '{"count": 1, "score": NaN, "ok": true}', hi),
        ("json-types-valid", JSON_TYPES, "min", -0.05, req(),
         '{"count": 3, "score": 1.5, "ok": false, "note": null}', hi),
        ("json-bool-not-int", JSON_TYPES, "min", -0.05, req(),
         '{"count": true, "score": 1.5, "ok": false}', hi),
        ("json-float-not-int", JSON_TYPES, "min", -0.05, req(),
         '{"count": 1.0, "score": 1.5, "ok": false}', hi),
        ("json-bool-not-number", JSON_TYPES, "min", -0.05, req(),
         '{"count": 1, "score": false, "ok": true}', hi),
        ("json-enum-null-valid", JSON_ENUM_NULL, "min", -0.05, req(), '{"type": null}', hi),
        ("json-enum-value-valid", JSON_ENUM_NULL, "min", -0.05, req(), '{"type": "b"}', hi),
        ("json-enum-unknown", JSON_ENUM_NULL, "min", -0.05, req(), '{"type": "c"}', hi),
        ("json-enum-null-string", JSON_ENUM_NULL, "min", -0.05, req(), '{"type": "null"}', hi),
        # requests
        ("request-tools-bypass", LABELS, "min", -0.05, req(tools=[{"type": "function"}]), "refund", hi),
        ("request-n2-bypass", LABELS, "min", -0.05, req(n=2), "refund", hi),
        ("request-last-assistant-bypass", LABELS, "min", -0.05,
         {"messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}]}, "refund", hi),
        ("request-image-only-bypass", LABELS, "min", -0.05,
         {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]}, "refund", hi),
        ("request-content-parts", LABELS, "min", -0.05,
         {"messages": [{"role": "user", "content": [{"type": "text", "text": "where is "},
                                                    {"type": "text", "text": "my refund "}]}]}, "refund", hi),
        ("request-tool-choice-none", LABELS, "min", -0.05, req(tool_choice="none"), "refund", hi),
    ]
    out = []
    for name, task, how, threshold, request, content, lps in c:
        out.append(make(name, task, how, threshold, request, content, lps))
    out.append(make("request-wrapper-stripped", LABELS, "min", -0.05,
                    req("Classify this message:\nwhere is my refund\nAnswer with the label."), "refund", hi,
                    prefix="Classify this message:\n", suffix="\nAnswer with the label."))
    return out


def make(name, task, how, threshold, request, content, lps, prefix="", suffix="") -> dict:
    reason = bypass_reason(request)
    expect: dict = {"bypass": reason}
    if reason is None:
        d = decide(content, lps, task, threshold, how)
        expect.update({"student_input": student_input(request, prefix, suffix), "answer": d["answer"], "valid": d["valid"],
                       "score": None if math.isinf(d["score"]) else d["score"], "route": d["route"]})
    else:
        expect["route"] = BYPASS
    assert expect["route"] in ("student", UPSTREAM, BYPASS)
    return {"name": name, "task": task, "route": {"aggregate": how, "threshold": threshold},
            "input_prefix": prefix, "input_suffix": suffix, "request": request,
            "student": {"content": content, "logprobs": lps}, "expect": expect}


def write(out: Path) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for case in cases():
        path = out / f"{case['name']}.json"
        path.write_text(json.dumps(case, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        paths.append(path)
    return paths


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Write the router contract fixtures")
    p.add_argument("--out", type=Path, default=Path("router/testdata"))
    args = p.parse_args(argv)
    for old in args.out.glob("*.json"):
        old.unlink()
    print(f"wrote {len(write(args.out))} fixtures to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
