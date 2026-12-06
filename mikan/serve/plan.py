"""Phase 4 plan: what each step sends to Modal and how results are summarised. Standard library only.

The plan itself (students, quantization recipe, decision variant, benchmark settings) is fixed in
``configs/phase4.json`` before any quantized model predicts golden.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from ..intake.runs import load_split, read_jsonl
from ..train.examples import attach_frame_targets, attach_json_targets, attach_targets, nested_subset, student_system, task_kind

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / "configs" / "phase4.json"
OUT = REPO / "runs" / "phase4"
VARIANTS = ("w4a16", "w4a16-free", "bf16", "q4_k_m")
VAL_ONLY = {"w4a16-free"}


def load_config(path: Path = CONFIG) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def out_dir(cfg: dict) -> Path:
    """Where a plan's runs go: its ``"out"`` (repo-relative), else ``runs/phase4``."""
    return REPO / cfg["out"] if "out" in cfg else OUT


def _lines(path: Path) -> list[str]:
    return [x.strip() for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def constraint(data: Path) -> dict:
    """vLLM ``structured_outputs`` for a task: a label choice, or a JSON schema."""
    data = Path(data)
    kind = task_kind(data)
    if kind == "frames":
        from ..frames import json_schema

        return {"json": json_schema(_lines(data / "intents.txt"), _lines(data / "slot_types.txt"))}
    if kind == "json":
        return {"json": json.loads((data / "schema.json").read_text(encoding="utf-8"))}
    return {"choice": _lines(data / "labels.txt")}


MAX_TOKENS = {"labels": 24, "frames": 96, "json": 256}  # same budgets as training and scoring


def max_tokens(cfg: dict, data: Path) -> int:
    """Decoding budget for the task's kind: the plan's value if it sets one, else the training default."""
    return {**MAX_TOKENS, **cfg["evaluation"]["max_tokens"]}[task_kind(data)]


def calibration_pairs(cfg: dict, task: str, root: Path = REPO) -> list[list[str]]:
    """``[text, teacher target]`` pairs from train only: the format the adapter was trained on."""
    c, t = cfg["quantization"]["calibration"], cfg["tasks"][task]
    data = root / t["data"]
    rows = read_jsonl(data / "train.jsonl")
    teacher = read_jsonl(root / t["teacher_run"] / "train_preds.jsonl")
    kind = task_kind(data)
    if kind == "frames":
        targets, _ = attach_frame_targets(rows, "teacher", teacher, set(_lines(data / "intents.txt")),
                                          set(_lines(data / "slot_types.txt")))
    elif kind == "json":
        schema = json.loads((data / "schema.json").read_text(encoding="utf-8"))
        targets, _ = attach_json_targets(rows, "teacher", teacher, schema)
    else:
        targets = attach_targets(rows, "teacher", teacher)
    return [[r["text"], r["target"]] for r in nested_subset(targets, c["n"], c["seed"])]


def student_request(cfg: dict, student: str, split: str, root: Path = REPO) -> dict:
    """Short student prompt (as in training) for every item of ``split``."""
    data = root / cfg["tasks"][cfg["students"][student]["task"]]["data"]
    rows = load_split(data, split)
    return {"rows": rows, "system": student_system(data, task_kind(data)), "texts": [r["text"] for r in rows],
            "constraint": constraint(data), "max_tokens": max_tokens(cfg, data)}


def teacher_request(cfg: dict, task: str, split: str, root: Path = REPO) -> dict:
    """The teacher's prompt exactly as in its labelling run: fixed examples or retrieved examples."""
    from ..prompts import retrieved_systems, task_setup

    t = cfg["tasks"][task]
    data, teacher = root / t["data"], t["teacher"]
    rows = load_split(data, split)
    if teacher["prompt"] == "retrieved":
        system: str | list[str] = retrieved_systems(data, rows, teacher["k"])
    else:
        system = task_setup(data, teacher["shots"], True)["system"]
    return {"rows": rows, "system": system, "texts": [r["text"] for r in rows],
            "constraint": constraint(data), "max_tokens": max_tokens(cfg, data)}


def run_dir(student: str, variant: str, out: Path = OUT) -> Path:
    return Path(out) / f"{student}-{variant}"


def check_eval_allowed(student: str, variant: str, split: str, out: Path = OUT, force: bool = False) -> None:
    """Golden is predicted once per variant, only after its val run, and never for val-only variants."""
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    if split != "golden":
        return
    d = run_dir(student, variant, out)
    if variant in VAL_ONLY:
        raise ValueError(f"{variant} is a val-only diagnostic")
    if not (d / "val_preds.jsonl").exists():
        raise ValueError(f"{d.name}: run val before golden")
    if (d / "golden_preds.jsonl").exists() and not force:
        raise ValueError(f"{d.name}: golden already predicted (one look only)")


def bench_passes(cfg: dict, smoke: bool = False) -> list[dict]:
    """Warmup, latency and throughput passes over consecutive, disjoint item ranges."""
    b = cfg["benchmark"]
    spec = [{"name": "warmup", "n": b["warmup"], "concurrency": 8}]
    if smoke:
        spec += [{"name": "latency", "n": 10, "concurrency": 1}, {"name": "throughput", "n": 48, "concurrency": 16}]
    else:
        spec += [{"name": "latency", **b["latency_pass"]}, {"name": "throughput", **b["throughput_pass"]}]
    start = 0
    for p in spec:
        p["start"], start = start, start + p["n"]
    return spec


def percentile(xs: list[float], q: float) -> float:
    """Linear-interpolated percentile, ``q`` in [0, 100]."""
    if not xs:
        return math.nan
    s = sorted(xs)
    pos = (len(s) - 1) * q / 100
    lo, hi = math.floor(pos), math.ceil(pos)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def usd_per_hour(cfg: dict, gpu: str) -> dict:
    b = cfg["benchmark"]
    r, c = b["rates_usd_per_hour_checked_2026_12_01"], b["containers"][gpu]
    gpu_only = r[gpu]
    return {"gpu": gpu_only, "container": gpu_only + c["cpu"] * r["cpu_core"] + c["memory_gib"] * r["memory_gib"]}


def summarize(records: list[dict], wall: float, rates: dict) -> dict:
    """Latency percentiles, throughput, and cost per 1k calls for one load pass."""
    lat = [r["latency"] for r in records]
    n = len(records)
    out_tok = sum(r.get("completion_tokens", 0) for r in records)
    return {
        "n": n,
        "wall_seconds": wall,
        "latency_p50_ms": 1000 * percentile(lat, 50),
        "latency_p95_ms": 1000 * percentile(lat, 95),
        "latency_mean_ms": 1000 * sum(lat) / n if n else math.nan,
        "requests_per_second": n / wall if wall else math.nan,
        "output_tokens_per_second": out_tok / wall if wall else math.nan,
        "prompt_tokens_mean": sum(r.get("prompt_tokens", 0) for r in records) / n if n else math.nan,
        "completion_tokens_mean": out_tok / n if n else math.nan,
        "usd_per_1k_calls_gpu": rates["gpu"] / 3600 * wall / n * 1000 if n else math.nan,
        "usd_per_1k_calls_container": rates["container"] / 3600 * wall / n * 1000 if n else math.nan,
    }
