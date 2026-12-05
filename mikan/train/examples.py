"""Training targets and subsets for SFT and GRPO. Standard library only, so it is unit-testable anywhere.

A student is trained on a short prompt (instruction + message, no label list and no
examples). It must learn the label set (or frame schema) itself; the short prompt is what
keeps inference cheap.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

STUDENT_SYSTEM = (
    "Classify the online-banking customer message into exactly one intent. "
    "Reply with the intent label only."
)
STUDENT_FRAMES_SYSTEM = (
    "Parse the voice-assistant request into a JSON frame with its intent and slots. "
    "Reply with the JSON only."
)
STUDENT_JSON_SYSTEM = (
    "Extract the requested fields into a JSON object matching the task schema. "
    "Reply with the JSON only."
)
SYSTEMS = {"labels": STUDENT_SYSTEM, "frames": STUDENT_FRAMES_SYSTEM, "json": STUDENT_JSON_SYSTEM}

TARGET_SOURCES = ("teacher", "gold")


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def task_kind(task_dir: Path) -> str:
    d = Path(task_dir)
    if (d / "slot_types.txt").exists():
        return "frames"
    if (d / "schema.json").exists():
        return "json"
    return "labels"


def thinking_kwargs(tok) -> dict:
    """Pass ``enable_thinking=False`` only when the tokenizer's chat template declares it (e.g. Qwen3)."""
    tpl = getattr(tok, "chat_template", None) or ""
    return {"enable_thinking": False} if "enable_thinking" in tpl else {}


def student_messages(text: str, kind: str = "labels", system: str | None = None) -> list[dict]:
    """Short student prompt: ``system`` (a task's own prompt) or the default for ``kind``, then the input."""
    return [{"role": "system", "content": system or SYSTEMS[kind]}, {"role": "user", "content": text}]


def student_system(task_dir: Path, kind: str) -> str:
    """The task's ``student_system.txt`` if it has one (tasks built from logs do), else the default for ``kind``."""
    path = Path(task_dir) / "student_system.txt"
    if path.exists():
        text = path.read_text(encoding="utf-8").strip()
        if text:
            return text
    return SYSTEMS[kind]


def attach_targets(rows: list[dict], source: str, teacher_preds: list[dict] | None = None) -> list[dict]:
    """Return ``{"id", "text", "target"}`` rows, with targets from the teacher or the ground truth."""
    if source not in TARGET_SOURCES:
        raise ValueError(f"source must be one of {TARGET_SOURCES}")
    if source == "gold":
        return [{"id": r["id"], "text": r["text"], "target": r["label"]} for r in rows]
    if teacher_preds is None:
        raise ValueError("teacher targets need teacher predictions")
    by_id = {p["id"]: p["pred"].strip() for p in teacher_preds}
    missing = [r["id"] for r in rows if r["id"] not in by_id]
    if missing:
        raise ValueError(f"{len(missing)} train rows have no teacher prediction, e.g. {missing[:3]}")
    return [{"id": r["id"], "text": r["text"], "target": by_id[r["id"]]} for r in rows]


def seeded_order(rows: list[dict], seed: int = 0) -> list[dict]:
    order = list(rows)
    random.Random(seed).shuffle(order)
    return order


_MARKER = "\u241fMIKAN-MARKER\u241f"


def end_of_turn(tok, **template_kwargs) -> str:
    """What the tokenizer's chat template writes after an assistant message, e.g. ``<|im_end|>`` for Qwen.

    Renders a conversation that ends in an assistant message containing a marker and returns the text after
    the marker, without trailing whitespace (the newline some templates add between turns is not part of the
    stop token). ``template_kwargs`` go to ``apply_chat_template`` (e.g. ``enable_thinking=False``).
    """
    text = tok.apply_chat_template(
        [{"role": "user", "content": "u"}, {"role": "assistant", "content": _MARKER}],
        tokenize=False, **template_kwargs,
    )
    if text.count(_MARKER) != 1:
        raise ValueError("the chat template did not render the assistant message exactly once")
    suffix = text.split(_MARKER, 1)[1].rstrip()
    if not suffix:
        raise ValueError("the chat template writes nothing after an assistant message")
    return suffix


def nested_subset(rows: list[dict], n: int, seed: int = 0) -> list[dict]:
    """First ``n`` rows of one seeded shuffle, so smaller subsets are contained in larger ones."""
    if n <= 0 or n >= len(rows):
        return list(rows)
    return seeded_order(rows, seed)[:n]


def attach_frame_targets(rows: list[dict], source: str, teacher_preds: list[dict] | None = None,
                         intents: set[str] | None = None, slot_types: set[str] | None = None) -> tuple[list[dict], int]:
    """Frames version of ``attach_targets``: the target is the frame's canonical JSON string.

    Teacher outputs that do not parse against the schema are dropped (they cannot be a
    training target); the count is returned so it is reported, not hidden.
    """
    from ..frames import parse, to_json

    if source not in TARGET_SOURCES:
        raise ValueError(f"source must be one of {TARGET_SOURCES}")
    if source == "gold":
        return [{"id": r["id"], "text": r["text"], "target": to_json(r["frame"])} for r in rows], 0
    if teacher_preds is None:
        raise ValueError("teacher targets need teacher predictions")
    by_id = {p["id"]: p["pred"] for p in teacher_preds}
    missing = [r["id"] for r in rows if r["id"] not in by_id]
    if missing:
        raise ValueError(f"{len(missing)} train rows have no teacher prediction, e.g. {missing[:3]}")
    out, dropped = [], 0
    for r in rows:
        frame = parse(by_id[r["id"]], intents, slot_types)
        if frame is None:
            dropped += 1
            continue
        out.append({"id": r["id"], "text": r["text"], "target": to_json(frame)})
    return out, dropped


def attach_json_targets(rows: list[dict], source: str, teacher_preds: list[dict] | None = None,
                        schema: dict | None = None) -> tuple[list[dict], int]:
    """JSON-task version of ``attach_targets``: target is the validated JSON string; invalid teacher outputs drop."""
    from ..jsontask import parse, to_json

    if source not in TARGET_SOURCES:
        raise ValueError(f"source must be one of {TARGET_SOURCES}")
    if source == "gold":
        return [{"id": r["id"], "text": r["text"], "target": to_json(r["json"])} for r in rows], 0
    if teacher_preds is None:
        raise ValueError("teacher targets need teacher predictions")
    by_id = {p["id"]: p["pred"] for p in teacher_preds}
    missing = [r["id"] for r in rows if r["id"] not in by_id]
    if missing:
        raise ValueError(f"{len(missing)} train rows have no teacher prediction, e.g. {missing[:3]}")
    out, dropped = [], 0
    for r in rows:
        obj = parse(by_id[r["id"]], schema)
        if obj is None:
            dropped += 1
            continue
        out.append({"id": r["id"], "text": r["text"], "target": to_json(obj)})
    return out, dropped


def load_task(data: Path, task: str, targets: str, teacher_dir: str = "teacher") -> dict:
    """Train / val / golden rows plus targets for ``data/<task>`` (labels, frames, or json)."""
    tdir = Path(data) / task
    kind = task_kind(tdir)
    rows = read_jsonl(tdir / "train.jsonl")
    teacher = read_jsonl(Path(data) / teacher_dir / "train_preds.jsonl") if targets == "teacher" else None
    dropped = 0
    schema = None
    if kind == "frames":
        intents = set((tdir / "intents.txt").read_text().split())
        types = set((tdir / "slot_types.txt").read_text().split())
        train, dropped = attach_frame_targets(rows, targets, teacher, intents, types)
    elif kind == "json":
        schema = json.loads((tdir / "schema.json").read_text(encoding="utf-8"))
        train, dropped = attach_json_targets(rows, targets, teacher, schema)
    else:
        train = attach_targets(rows, targets, teacher)
    return {"kind": kind, "system": student_system(tdir, kind), "train": train, "dropped_invalid_targets": dropped,
            "val": read_jsonl(tdir / "val.jsonl"), "golden": read_jsonl(tdir / "golden.jsonl"),
            **({"schema": schema} if schema is not None else {})}
