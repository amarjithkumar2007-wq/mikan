"""The routing rule: answer with the student, or send the call to the upstream API.

The student's answer is kept when it is valid for the task schema and its confidence score is at least the
threshold. The score aggregates the log-probabilities of the tokens the student generated:

- ``min``: the least confident token (one doubtful token is enough to escalate)
- ``mean``: the average token log-probability
- ``sum``: the sequence log-probability

An answer with no tokens scores ``-inf``. The Go proxy (``router/internal/route``) implements the same rule and is
checked against the same contract fixtures (``router/testdata/*.json``), so the served router behaves exactly like
the evaluated one. Keep the two in step: change both, then regenerate the fixtures (``python -m mikan.route.fixtures``).
"""

from __future__ import annotations

import json
import math

AGGREGATES = ("min", "mean", "sum")
STUDENT, UPSTREAM = "student", "upstream"


def py_strip(text: str) -> str:
    """``str.strip()``; named so the Go port (``pyStrip``) has an exact reference: Python strips every character for
    which ``str.isspace`` is true, including U+001C..U+001F, which Go's ``unicode.IsSpace`` does not."""
    return text.strip()


def aggregate(logprobs: list[float], how: str) -> float:
    if how not in AGGREGATES:
        raise ValueError(f"aggregate must be one of {AGGREGATES}")
    if not logprobs:
        return -math.inf
    if how == "min":
        return min(logprobs)
    total = 0.0
    for x in logprobs:  # left to right, as in Go, so sums are bit-identical
        total += x
    return total if how == "sum" else total / len(logprobs)


def valid(content: str, task: dict) -> bool:
    """Whether the student's answer is a valid output for the task (``labels``, ``frames``, or ``json``),
    by the same rules as evaluation."""
    if task["kind"] == "labels":
        return py_strip(content) in set(task["labels"])
    if task["kind"] == "frames":
        return parse_frame(content, set(task["intents"]), set(task["slot_types"])) is not None
    if task["kind"] == "json":
        from ..jsontask import parse

        return parse(content, task["schema"]) is not None
    raise ValueError(f"unknown task kind {task['kind']!r}")


def parse_frame(raw: str, intents: set[str], slot_types: set[str]) -> dict | None:
    """``mikan.frames.parse`` with the schema required (kept separate so the contract is explicit)."""
    from ..frames import parse

    return parse(raw, intents, slot_types)


def answer(content: str, task: dict) -> str:
    """The student's answer as evaluation reads it (``mikan.train.gen.postprocess``): the first line of a label
    reply, the whole stripped reply for frames. This is also what the router returns to the client."""
    text = py_strip(content)
    if task["kind"] == "labels":
        text = py_strip(text.split("\n")[0])
    return text


def decide(content: str, logprobs: list[float], task: dict, threshold: float, how: str) -> dict:
    """``{"route", "answer", "valid", "score"}`` for one student reply."""
    text = answer(content, task)
    ok = valid(text, task)
    score = aggregate(logprobs, how)
    return {"route": STUDENT if ok and score >= threshold else UPSTREAM, "answer": text, "valid": ok, "score": score}


BYPASS = "bypass"


def bypass_reason(request: dict) -> str | None:
    """Why a chat request cannot go to the student at all (it goes straight upstream), or None.

    The student was trained on single answers to the last user message, so requests asking for tools, several
    choices or a reply to something other than a user message bypass it.
    """
    if request.get("tools") or request.get("functions") or request.get("tool_choice") not in (None, "none"):
        return "tools"
    if request.get("n") not in (None, 1):
        return "n"
    messages = request.get("messages")
    if not isinstance(messages, list) or not messages:
        return "no_messages"
    last = messages[-1]
    if not isinstance(last, dict) or last.get("role") != "user":
        return "last_message_not_user"
    if message_text(last.get("content")) is None:
        return "non_text_input"
    return None


def message_text(content) -> str | None:
    """A message's text: a string, or the text parts of a content list joined (as ``mikan.intake.logs`` reads them)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [p.get("text", "") for p in content
                 if isinstance(p, dict) and p.get("type") in ("text", "input_text", "output_text")]
        if parts and all(isinstance(x, str) for x in parts):
            return "".join(parts)
    return None


def student_input(request: dict, prefix: str = "", suffix: str = "") -> str:
    """The student's input: the last user message, without the shared wrapper lines Phase 5 stripped when it built
    the training data (``prefix``/``suffix`` from ``intake/ingest.json``), then stripped of surrounding whitespace."""
    text = message_text(request["messages"][-1]["content"])
    if prefix and text.startswith(prefix):
        text = text[len(prefix):]
    if suffix and text.endswith(suffix):
        text = text[: len(text) - len(suffix)]
    return py_strip(text)


def task_from_dir(task_dir) -> dict:
    """The task schema the rule needs, from a prepared data dir."""
    from pathlib import Path

    d = Path(task_dir)

    def lines(name: str) -> list[str]:
        return [x.strip() for x in (d / name).read_text(encoding="utf-8").splitlines() if x.strip()]

    if (d / "slot_types.txt").exists():
        return {"kind": "frames", "intents": lines("intents.txt"), "slot_types": lines("slot_types.txt")}
    if (d / "schema.json").exists():
        return {"kind": "json", "schema": json.loads((d / "schema.json").read_text(encoding="utf-8"))}
    return {"kind": "labels", "labels": lines("labels.txt")}


def score_json(score: float) -> float | None:
    """JSON has no infinity; fixtures and route files write ``-inf`` as null."""
    return None if math.isinf(score) else score


def dumps(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, allow_nan=False)
