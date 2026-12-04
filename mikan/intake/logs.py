"""Read API logs into one record format, drop duplicates and group the calls by prompt template.

Accepted formats (JSON Lines, detected per line, so one file may mix them):

- **OpenAI Chat Completions**: ``{"request": {"model", "messages": [...]}, "response": {"choices": [...]}}``
- **OpenAI Batch**: the output file (``{"custom_id", "response": {"status_code", "body"}, "error"}``) joined
  with its input file (``{"custom_id", "body": {"messages": [...]}}``) by ``custom_id``
- **Anthropic Messages**: ``{"request": {"system", "messages"}, "response": {"type": "message", "content": [...]}}``
- **Anthropic Message Batches**: results (``{"custom_id", "result": {"type", "message"}}``) joined with the
  requests (``{"custom_id", "params": {"system", "messages"}}``)
- **Generic**: ``{"input": "...", "output": "...", "system": "..."(optional)}``

For each call the **input** is the text of the last user message, the **output** is the assistant's text
reply, and the **template** is everything that came before the input (the system prompt and any earlier
turns, such as few-shot examples written as turns). Calls whose template starts with the same first
paragraph belong to the same task. Failed calls, and replies with no text (for example tool calls),
are skipped and counted, never silently dropped.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

_WS = re.compile(r"\s+")


@dataclass
class Call:
    """One logged call after reading: the template, the variable input, the model's reply."""

    template: str
    input: str
    output: str
    model: str = ""
    truncated: bool = False


@dataclass
class ReadStats:
    lines: int = 0
    calls: int = 0
    skipped: Counter = field(default_factory=Counter)
    formats: Counter = field(default_factory=Counter)
    truncated: int = 0

    def as_dict(self) -> dict:
        return {"lines": self.lines, "calls": self.calls, "truncated": self.truncated,
                "formats": dict(self.formats), "skipped": dict(self.skipped)}


class Skip(Exception):
    """A line that is a valid log record but carries no usable call (the reason is counted)."""


def _text(content) -> str | None:
    """Text of a message ``content``: a string, or a list of parts of which the text parts are joined."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") in ("text", "input_text", "output_text")]
        if parts:
            return "".join(parts)
    return None


def _split_messages(messages: list, system: str | None = None) -> tuple[str, str]:
    """``(template, input)`` from a message list: the input is the last user message, the template the rest."""
    if not isinstance(messages, list) or not messages:
        raise Skip("no_messages")
    last = messages[-1]
    if not isinstance(last, dict) or last.get("role") != "user":
        raise Skip("last_message_not_user")
    text = _text(last.get("content"))
    if text is None:
        raise Skip("non_text_input")
    head = [system] if system else []
    for m in messages[:-1]:
        if not isinstance(m, dict):
            raise Skip("bad_message")
        body = _text(m.get("content"))
        if body is None:
            raise Skip("non_text_input")
        role = m.get("role", "")
        if role in ("system", "developer") and not head and not system:
            head.append(body)
        else:
            head.append(f"[{role}] {body}")
    return "\n\n".join(head), text


def _anthropic_system(system) -> str | None:
    if system is None or isinstance(system, str):
        return system
    return _text(system)


def _openai_reply(body: dict) -> tuple[str, bool]:
    choices = body.get("choices") if isinstance(body, dict) else None
    if not choices:
        raise Skip("no_choices")
    choice = choices[0]
    msg = choice.get("message") or {}
    if msg.get("refusal"):
        raise Skip("refusal")
    text = _text(msg.get("content"))
    if text is None:
        raise Skip("no_text_reply")  # tool calls and other non-text replies
    return text, choice.get("finish_reason") == "length"


def _anthropic_reply(message: dict) -> tuple[str, bool]:
    if not isinstance(message, dict) or message.get("type") not in ("message", None):
        raise Skip("not_a_message")
    text = _text(message.get("content"))
    if text is None:
        raise Skip("no_text_reply")
    return text, message.get("stop_reason") == "max_tokens"


def parse_record(rec: dict, requests: dict[str, dict] | None = None) -> tuple[str, Call]:
    """``(format, call)`` for one log line; raises ``Skip`` for a call to count but not use, ``ValueError``
    for a line in no known format."""
    if not isinstance(rec, dict):
        raise ValueError("a log line must be a JSON object")
    if "input" in rec and "output" in rec and isinstance(rec["input"], str):
        if not isinstance(rec["output"], str):
            raise Skip("no_text_reply")
        template = rec.get("system") or rec.get("template") or ""
        return "generic", Call(template, rec["input"], rec["output"], str(rec.get("model", "")))

    if "custom_id" in rec:  # a batch result, joined with its request
        if requests is None:
            raise ValueError("batch results need the batch input file (--requests)")
        req = requests.get(str(rec["custom_id"]))
        if req is None:
            raise Skip("no_matching_request")
        if "result" in rec:  # Anthropic Message Batches
            result = rec["result"] or {}
            if result.get("type") != "succeeded":
                raise Skip(f"batch_{result.get('type', 'unknown')}")
            params = req.get("params") or {}
            template, text = _split_messages(params.get("messages"), _anthropic_system(params.get("system")))
            out, cut = _anthropic_reply(result.get("message"))
            return "anthropic_batch", Call(template, text, out, str(params.get("model", "")), cut)
        if rec.get("error"):
            raise Skip("batch_error")
        resp = rec.get("response") or {}
        if resp.get("status_code", 200) != 200:
            raise Skip("http_error")
        body = req.get("body") or {}
        template, text = _split_messages(body.get("messages"))
        out, cut = _openai_reply(resp.get("body") or {})
        return "openai_batch", Call(template, text, out, str(body.get("model", "")), cut)

    req, resp = rec.get("request"), rec.get("response")
    if isinstance(req, dict) and isinstance(resp, dict):
        if rec.get("error") or resp.get("error"):
            raise Skip("error")
        if "choices" in resp:
            template, text = _split_messages(req.get("messages"))
            out, cut = _openai_reply(resp)
            return "openai_chat", Call(template, text, out, str(req.get("model") or resp.get("model", "")), cut)
        if "content" in resp:
            template, text = _split_messages(req.get("messages"), _anthropic_system(req.get("system")))
            out, cut = _anthropic_reply(resp)
            return "anthropic_messages", Call(template, text, out, str(req.get("model") or resp.get("model", "")), cut)
    raise ValueError("unknown log format")


def _read_jsonl(path: Path):
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield lineno, json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{lineno}: invalid JSON ({e})") from None


def read_requests(paths: list[Path]) -> dict[str, dict]:
    """Batch input files (OpenAI or Anthropic), indexed by ``custom_id``."""
    out: dict[str, dict] = {}
    for path in paths:
        for lineno, rec in _read_jsonl(Path(path)):
            cid = rec.get("custom_id") if isinstance(rec, dict) else None
            if cid is None:
                raise ValueError(f"{path}:{lineno}: batch input lines need custom_id")
            if str(cid) in out:
                raise ValueError(f"{path}:{lineno}: duplicate custom_id {cid!r}")
            out[str(cid)] = rec
    return out


def read_logs(paths: list[Path], requests: dict[str, dict] | None = None) -> tuple[list[Call], ReadStats]:
    stats = ReadStats()
    calls: list[Call] = []
    for path in paths:
        for lineno, rec in _read_jsonl(Path(path)):
            stats.lines += 1
            try:
                fmt, call = parse_record(rec, requests)
            except Skip as s:
                stats.skipped[str(s)] += 1
                continue
            except ValueError as e:
                raise ValueError(f"{path}:{lineno}: {e}") from None
            stats.formats[fmt] += 1
            stats.truncated += call.truncated
            calls.append(call)
    stats.calls = len(calls)
    return calls, stats


# --- grouping and duplicates -------------------------------------------------------------------------

def template_key(template: str) -> str:
    """Calls belong to the same task when their template's first paragraph matches (whitespace-normalised).

    The first paragraph is the instruction; what follows (label lists, few-shot examples, retrieved examples)
    may differ per call without making it a different task.
    """
    first = template.strip().split("\n\n", 1)[0]
    return hashlib.sha256(_WS.sub(" ", first).strip().encode("utf-8")).hexdigest()[:12]


def normalize_text(text: str) -> str:
    return _WS.sub(" ", text.strip().lower())


def item_id(group: str, text: str) -> str:
    return "log-" + hashlib.sha256(f"{group}\n{normalize_text(text)}".encode("utf-8")).hexdigest()[:16]


def _common_prefix(texts: list[str]) -> str:
    lo, hi = min(texts), max(texts)
    n = 0
    while n < len(lo) and lo[n] == hi[n]:
        n += 1
    return lo[:n]


def strip_shared_wrapper(inputs: list[str], min_items: int = 20) -> tuple[str, str]:
    """``(prefix, suffix)`` every input shares, cut back to whole lines, for templates written into the user
    message (``"Classify this message:\\n{text}"``). Only whole lines are stripped, and only when the group is
    large enough, so text that merely happens to start the same way is never cut."""
    if len(inputs) < min_items:
        return "", ""
    prefix = _common_prefix(inputs)
    prefix = prefix[: prefix.rfind("\n") + 1] if "\n" in prefix else ""
    rest = [t[len(prefix):] for t in inputs]
    suffix = _common_prefix([t[::-1] for t in rest])[::-1]
    suffix = suffix[suffix.find("\n"):] if "\n" in suffix else ""
    if any(not t[: len(t) - len(suffix)].strip() for t in rest):  # stripping would leave an empty input
        return "", ""
    return prefix, suffix


@dataclass
class Group:
    key: str
    template_head: str  # first line of the first template seen, for display
    records: list[dict]
    models: Counter
    duplicates: int = 0
    conflicts: int = 0
    wrapper: tuple[str, str] = ("", "")

    def summary(self) -> dict:
        return {"key": self.key, "n": len(self.records), "template_head": self.template_head,
                "models": dict(self.models), "duplicates_dropped": self.duplicates,
                "conflicting_duplicates": self.conflicts,
                "wrapper_stripped": {"prefix_chars": len(self.wrapper[0]), "suffix_chars": len(self.wrapper[1])}}


def group_calls(calls: list[Call]) -> list[Group]:
    """Group by template, strip shared wrappers, drop duplicate inputs. Largest group first.

    A duplicate input keeps its most common reply (the first seen on a tie); duplicates with different
    replies are counted as conflicts. Records are ``{"id", "text", "output", "truncated"}``.
    """
    by_key: dict[str, list[Call]] = defaultdict(list)
    for c in calls:
        by_key[template_key(c.template)].append(c)
    groups = []
    for key, items in by_key.items():
        prefix, suffix = strip_shared_wrapper([c.input for c in items])
        seen: dict[str, list[Call]] = {}
        for c in items:
            text = c.input[len(prefix): len(c.input) - len(suffix)].strip()
            seen.setdefault(normalize_text(text), []).append(Call(c.template, text, c.output, c.model, c.truncated))
        records, dupes, conflicts = [], 0, 0
        for norm_text, same in seen.items():
            if not norm_text:
                continue
            dupes += len(same) - 1
            counts = Counter(c.output for c in same)
            conflicts += len(counts) > 1
            best = max(counts.values())
            chosen = next(c for c in same if counts[c.output] == best)
            records.append({"id": item_id(key, chosen.input), "text": chosen.input, "output": chosen.output,
                            "truncated": chosen.truncated})
        head = items[0].template.strip().split("\n", 1)[0][:120]
        groups.append(Group(key, head, records, Counter(c.model for c in items), dupes, conflicts, (prefix, suffix)))
    groups.sort(key=lambda g: (-len(g.records), g.key))
    return groups
