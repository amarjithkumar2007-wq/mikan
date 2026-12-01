"""Prompt format, decoding grammars and slot highlighting for the demo Space. Standard library only.

Kept identical to ``mikan.serve.gguf`` and ``mikan.frames`` (checked by ``tests/test_serve.py``).
"""

from __future__ import annotations

import json

BANKING_SYSTEM = ("Classify the online-banking customer message into exactly one intent. "
                  "Reply with the intent label only.")
FRAMES_SYSTEM = ("Parse the voice-assistant request into a JSON frame with its intent and slots. "
                 "Reply with the JSON only.")


def render(system: str, text: str) -> str:
    """Qwen3 chat prompt for one system + user turn, generation prompt added, thinking disabled."""
    return (f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{text}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n")


def labels_gbnf(labels: list[str]) -> str:
    """GBNF grammar that accepts exactly one of the labels."""
    def lit(s: str) -> str:
        return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'

    return "root ::= " + " | ".join(lit(x) for x in labels) + "\n"


def frame_schema(intents: list[str], slot_types: list[str]) -> dict:
    """The frame JSON schema used to constrain decoding in evaluation."""
    return {
        "type": "object",
        "properties": {
            "intent": {"type": "string", "enum": list(intents)},
            "slots": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "type": {"type": "string", "enum": list(slot_types)},
                        "value": {"type": "string", "minLength": 1},
                    },
                    "required": ["type", "value"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["intent", "slots"],
        "additionalProperties": False,
    }


def highlight(text: str, slots: list[dict]) -> list[tuple[str, str | None]]:
    """Split ``text`` into (span, slot type or None) pieces, matching slot values left to right."""
    lower, pos, spans = text.lower(), 0, []
    for s in slots:
        i = lower.find(s["value"].lower(), pos)
        if i < 0:
            i = lower.find(s["value"].lower())
            if i < 0 or any(a <= i < b for a, b, _ in spans):
                continue
        spans.append((i, i + len(s["value"]), s["type"]))
        pos = i + len(s["value"])
    spans.sort()
    out, cur = [], 0
    for a, b, t in spans:
        if a < cur:
            continue
        if a > cur:
            out.append((text[cur:a], None))
        out.append((text[a:b], t))
        cur = b
    if cur < len(text):
        out.append((text[cur:], None))
    return out


def parse_frame(raw: str) -> dict | None:
    try:
        obj = json.loads(raw)
    except (json.JSONDecodeError, ValueError):
        return None
    return obj if isinstance(obj, dict) and set(obj) == {"intent", "slots"} else None
