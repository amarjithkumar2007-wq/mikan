"""Prepare Few-NERD (8 coarse entity types) as Mikan's general JSON extraction task.

    uv run python -m mikan.data.fewnerd --out data/fewnerd

Source: DFKI-SLT/few-nerd (``supervised`` config, CC BY-SA 4.0), Ding et al., 2021.
Tokens are joined with single spaces so every entity span occurs verbatim in ``text``.

Outputs (records are ``{"id", "text", "json"}``):
    schema.json     JSON Schema for ``{"entities": [{"type", "text"}]}``
    student_system.txt  short student prompt
    fewshot.jsonl   ranked teacher-prompt examples (removed from train); every entity type
                    and empty-output example covered at rank 0
    train.jsonl     distillation inputs (official train minus few-shot, leaks, duplicates)
    val.jsonl       validation split (checkpoint selection; val[:300] is the teacher pilot)
    golden.jsonl    power-sized sample of the official test split, ground-truth entities
    manifest.json   source hashes, seed, counts, leakage & power stats
"""

from __future__ import annotations

import argparse
import json
import random
import urllib.request
from collections import defaultdict
from pathlib import Path

from ..eval.power import analytic_power, min_detectable_margin, required_n
from ..jsontask import grounded, validate_schema
from .banking77 import _sha256, normalize_text, write_jsonl

SOURCE = "https://huggingface.co/datasets/DFKI-SLT/few-nerd/resolve/refs%2Fconvert%2Fparquet/supervised/{split}/0000.parquet"
ENTITY_TYPES = ("art", "building", "event", "location", "organization", "other", "person", "product")

STUDENT_SYSTEM = (
    "Extract named entities from the text into JSON {\"entities\": [{\"type\", \"text\"}]} "
    "using the 8 Few-NERD coarse types. Reply with the JSON only."
)
TEACHER_INSTRUCTION = (
    "Extract named entities from the input into one JSON object {\"entities\": [{\"type\": ..., \"text\": ...}]} "
    "matching the schema below.\n"
    "Use only the 8 Few-NERD coarse types:\n"
    "- person: people, fictional characters\n"
    "- location: countries, cities, regions, landforms, nationalities/demonyms\n"
    "- organization: companies, institutions, sports teams, bands, political or religious groups\n"
    "- building: airports, hospitals, hotels, libraries, restaurants, stadiums, theaters, monuments\n"
    "- event: wars, battles, disasters, elections, protests, sports competitions/seasons\n"
    "- product: vehicles, aircraft, ships, weapons, software, electronics, food/drinks\n"
    "- art: films, TV shows, songs, albums, books, paintings, written works\n"
    "- other: languages, awards, laws, currencies, diseases, chemicals, astronomical/biological named terms\n"
    "Rules:\n"
    "- Copy each entity span verbatim from the input.\n"
    "- Do not extract dates, times, bare numbers, or generic common nouns.\n"
    "- Assign one type per span; output the JSON only."
)


def make_schema(entity_types: tuple[str, ...] | list[str] = ENTITY_TYPES) -> dict:
    return validate_schema({
        "type": "object",
        "properties": {
            "entities": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "type": {"type": "string", "enum": list(entity_types)},
                        "text": {"type": "string", "minLength": 1},
                    },
                    "required": ["type", "text"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["entities"],
        "additionalProperties": False,
    })


def extract_entities(tokens: list[str], tags: list[int], names: list[str]) -> list[dict]:
    """Convert IO token tags into ``[{"type": ..., "text": ...}]`` entity dicts."""
    entities: list[dict] = []
    i = 0
    n = len(tags)
    while i < n:
        tag = tags[i]
        if tag == 0:
            i += 1
            continue
        j = i + 1
        while j < n and tags[j] == tag:
            j += 1
        span = " ".join(tokens[i:j]).strip()
        if span:
            entities.append({"type": names[tag], "text": span})
        i = j
    return entities


def download(split: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        req = urllib.request.Request(SOURCE.format(split=split), headers={"User-Agent": "mikan-data"})
        with urllib.request.urlopen(req, timeout=180) as r:
            dest.write_bytes(r.read())
    return dest


def read_parquet(path: Path, split_tag: str) -> tuple[list[dict], list[str]]:
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    meta = json.loads(table.schema.metadata[b"huggingface"])
    names = meta["info"]["features"]["ner_tags"]["feature"]["names"]
    ids = table.column("id").to_pylist()
    toks_col = table.column("tokens").to_pylist()
    tags_col = table.column("ner_tags").to_pylist()
    rows = []
    for rid, toks, tags in zip(ids, toks_col, tags_col):
        text = " ".join(toks).strip()
        if not text:
            continue
        ents = extract_entities(toks, tags, names)
        rows.append({
            "id": f"fewnerd-{split_tag}-{rid}",
            "text": text,
            "json": {"entities": ents},
        })
    return rows, names[1:]


def balanced_parts(splits: dict[str, list[dict]]) -> dict:
    """Teacher run split for two Kaggle sessions: train_part1 = train[:end]; train_part2 = the rest of train plus
    val and golden, so both sessions label about the same number of items."""
    total = len(splits["train"]) + len(splits["val"]) + len(splits["golden"])
    return {"train_part1_end": min(len(splits["train"]), total // 2)}


def default_golden_size(delta: float = 0.03, disagreement: float = 0.30, power: float = 0.8,
                        confidence: float = 0.95) -> int:
    """Power-sized golden sample, at least 3,000 items when enough test rows exist."""
    return max(3000, required_n(disagreement, delta, 0.0, power, confidence))


def make_splits(
    train_raw: list[dict],
    val_raw: list[dict],
    test_raw: list[dict],
    *,
    seed: int = 0,
    n_train: int = 12_000,
    n_val: int = 2_000,
    n_golden: int | None = None,
    fewshot_per_type: int = 3,
) -> tuple[dict[str, list[dict]], dict]:
    """Deduplicate, strip leaks into val/test, pick a ranked few-shot pool, and size splits."""
    rng = random.Random(seed)
    all_test_texts = {normalize_text(r["text"]) for r in test_raw}

    def dedupe(rows: list[dict], forbid: set[str] | None = None) -> tuple[list[dict], int, int]:
        seen: set[str] = set()
        kept, leaked, dupes = [], 0, 0
        for r in rows:
            key = normalize_text(r["text"])
            if forbid is not None and key in forbid:
                leaked += 1
            elif key in seen:
                dupes += 1
            else:
                seen.add(key)
                kept.append(r)
        return kept, leaked, dupes

    test_clean, _, test_dup = dedupe(test_raw)
    val_clean, va_leak, va_dup = dedupe(val_raw, all_test_texts)
    val_texts = {normalize_text(r["text"]) for r in val_clean}
    train_clean, tr_leak_test, tr_dup = dedupe(train_raw, all_test_texts)
    before = len(train_clean)
    train_clean = [r for r in train_clean if normalize_text(r["text"]) not in val_texts]
    tr_in_val = before - len(train_clean)

    rng.shuffle(test_clean)
    target_golden = default_golden_size() if n_golden is None else n_golden
    golden = test_clean[:target_golden] if target_golden > 0 else test_clean

    rng.shuffle(val_clean)
    val = val_clean[:n_val] if n_val > 0 else val_clean

    rng.shuffle(train_clean)
    chosen: dict[str, int] = {}  # id -> rank
    # rank 0: cover empty-entities example plus rarest coarse entity types first
    empty_row = next((r for r in train_clean if not r["json"]["entities"]), None)
    if empty_row is not None:
        chosen[empty_row["id"]] = 0

    type_counts: dict[str, int] = defaultdict(int)
    for r in train_clean:
        for e in r["json"]["entities"]:
            type_counts[e["type"]] += 1
    covered: set[str] = set()
    for t in sorted(type_counts, key=lambda t: (type_counts[t], t)):
        if t in covered:
            continue
        r = next(r for r in train_clean if r["id"] not in chosen and any(e["type"] == t for e in r["json"]["entities"]))
        chosen[r["id"]] = 0
        covered |= {e["type"] for e in r["json"]["entities"]}

    by_type: dict[str, list[dict]] = defaultdict(list)
    for r in train_clean:
        for t in {e["type"] for e in r["json"]["entities"]}:
            by_type[t].append(r)
    for t in sorted(by_type):
        have = sum(1 for r in by_type[t] if r["id"] in chosen)
        for r in by_type[t]:
            if have >= fewshot_per_type:
                break
            if r["id"] not in chosen:
                chosen[r["id"]] = have
                have += 1

    fewshot = sorted(({**r, "rank": chosen[r["id"]]} for r in train_clean if r["id"] in chosen), key=lambda r: r["id"])
    train_pool = [r for r in train_clean if r["id"] not in chosen]
    train = train_pool[:n_train] if n_train > 0 else train_pool

    splits = {"fewshot": fewshot, "train": train, "val": val, "golden": golden}
    stats = {
        "train_leaked_into_test_removed": tr_leak_test,
        "train_duplicates_removed": tr_dup,
        "train_overlapping_val_removed": tr_in_val,
        "val_leaked_into_test_removed": va_leak,
        "val_duplicates_removed": va_dup,
        "test_duplicates_removed": test_dup,
        "available_clean_train": len(train_pool),
        "available_clean_val": len(val_clean),
        "available_clean_test": len(test_clean),
    }
    return splits, stats


def prepare(
    out: Path,
    *,
    raw_dir: Path | None = None,
    seed: int = 0,
    n_train: int = 12_000,
    n_val: int = 2_000,
    n_golden: int | None = None,
    fewshot_per_type: int = 3,
) -> dict:
    raw = raw_dir or (out / "raw")
    sources = {}
    loaded = {}
    entity_types = None
    for split, tag in (("train", "tr"), ("validation", "va"), ("test", "te")):
        p = download(split, raw / f"supervised-{split}.parquet")
        rows, types = read_parquet(p, tag)
        if entity_types is None:
            entity_types = types
        loaded[split] = rows
        sources[split] = {"url": SOURCE.format(split=split), "sha256": _sha256(p), "raw_rows": len(rows)}

    schema = make_schema(entity_types)
    splits, stats = make_splits(
        loaded["train"], loaded["validation"], loaded["test"],
        seed=seed, n_train=n_train, n_val=n_val, n_golden=n_golden, fewshot_per_type=fewshot_per_type,
    )

    out.mkdir(parents=True, exist_ok=True)
    (out / "schema.json").write_text(json.dumps(schema, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out / "student_system.txt").write_text(STUDENT_SYSTEM + "\n", encoding="utf-8")
    (out / "teacher_instruction.txt").write_text(TEACHER_INSTRUCTION + "\n", encoding="utf-8")
    (out / "parts.json").write_text(json.dumps(balanced_parts(splits)) + "\n", encoding="utf-8")
    for name, rows in splits.items():
        write_jsonl(out / f"{name}.jsonl", rows)

    gold = splits["golden"]
    ng = len(gold)
    manifest = {
        "dataset": "DFKI-SLT/few-nerd (supervised, 8 coarse entity types)",
        "license": "CC-BY-SA-4.0",
        "sources": sources,
        "seed": seed,
        "fewshot_per_type": fewshot_per_type,
        "entity_types": entity_types,
        "counts": {name: len(rows) for name, rows in splits.items()},
        "golden_power": {
            "delta": 0.03,
            "assumed_disagreement": 0.30,
            "required_n": required_n(0.30, 0.03, 0.0, 0.8, 0.95),
            "power_at_30pct": analytic_power(ng, 0.30, 0.03, 0.0, 0.95),
            "min_detectable_margin_at_30pct": min_detectable_margin(ng, 0.30, 0.8, 0.95),
        },
        "golden_empty_share": sum(not r["json"]["entities"] for r in gold) / ng,
        "golden_grounded_rate": sum(grounded(r["json"], r["text"], schema) for r in gold) / ng,
        **stats,
        "files_sha256": {
            p.name: _sha256(p)
            for p in sorted(out.glob("*.jsonl")) + [out / "schema.json", out / "student_system.txt",
                                                    out / "teacher_instruction.txt", out / "parts.json"]
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Prepare Few-NERD coarse entity extraction splits")
    p.add_argument("--out", default="data/fewnerd")
    p.add_argument("--raw-dir", type=Path, default=None, help="cache raw parquet outside --out (e.g. /tmp/fewnerd-raw)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-train", type=int, default=12_000)
    p.add_argument("--n-val", type=int, default=2_000)
    p.add_argument("--n-golden", type=int, default=0, help="0 = default power-sized golden set (3000)")
    p.add_argument("--fewshot-per-type", type=int, default=3)
    args = p.parse_args(argv)
    m = prepare(
        Path(args.out), raw_dir=args.raw_dir, seed=args.seed,
        n_train=args.n_train, n_val=args.n_val,
        n_golden=(args.n_golden or None), fewshot_per_type=args.fewshot_per_type,
    )
    print(json.dumps({k: v for k, v in m.items() if k not in ("files_sha256", "sources")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
