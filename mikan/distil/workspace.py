"""``mikan distil``: from API logs to the PASS/FAIL report, in stages that resume where they stopped.

Stages, each skipped when its output already exists:

1. **ingest**: read the logs, group calls by template, choose one group (one task), scrub personal data;
   only the scrubbed records of that group are written (``data/<name>/intake/records.jsonl``)
2. **infer**: label set or frame schema from the replies, a draft ``tasks/<name>.yaml`` and the student prompt;
   stops until ``delta`` is set
3. **freeze**: hash the config, label lists and student prompt (``intake/task.lock.json``); any later change
   is refused
4. **sample**: golden candidates, sized by power and stratified by the logged answer
5. **review**: accept or fix each candidate (a person in the terminal, or a reference file for tests)
6. **build**: ``golden``/``train``/``val`` splits and the logged replies as teacher predictions
   (``data/<name>-api/``); golden items never enter train or val
7. **train**: write the Kaggle run config and wait for the student's golden predictions
8. **report**: the pre-registered non-inferiority test, logged API (teacher) vs student

No teacher model is called: the logged replies are the teacher labels.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from ..intake.logs import group_calls, item_id, normalize_text, read_logs, read_requests
from ..scrub import Scrubber
from . import golden as gd
from .infer import draft_yaml, infer, rare

DEFAULT_SYSTEMS = {
    "labels": "Classify the input into exactly one of the task's labels. Reply with the label only.",
    "frames": "Parse the input into a JSON frame with its intent and slots. Reply with the JSON only.",
    "json": "Extract the requested fields into a JSON object matching the task schema. Reply with the JSON only.",
}
DONE, WAIT = 0, 3
# Assumed API-student disagreement for sizing the golden set when none is given. Exact frame/JSON match is
# stricter than a label, so students disagree with the teacher more often (20-25% on structured outputs vs 6-8% on labels).
ASSUMED_DISAGREEMENT = {"labels": 0.15, "frames": 0.25, "json": 0.25}


class Wait(Exception):
    """The pipeline needs the user (or a training run) before it can go on."""


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _lines(path: Path) -> list[str]:
    return [x.strip() for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


@dataclass
class Options:
    logs: list[Path]
    requests: list[Path]
    group: str | None = None
    scrub: str = "regex"
    delta: float | None = None
    student_system: str | None = None
    label_source: str | None = None
    disagreement: float | None = None  # None: the default for the task kind (ASSUMED_DISAGREEMENT)
    true_diff: float = 0.0
    max_golden_share: float = 0.3
    val_frac: float = 0.1
    max_val: int = 2000
    reference: Path | None = None
    interactive: bool = False
    student_model: str = "Qwen/Qwen3-0.6B"
    student_preds: Path | None = None
    seed: int = 0


class Workspace:
    def __init__(self, name: str, root: Path = Path(".")):
        if not name or "/" in name or name.endswith("-api"):
            raise ValueError("name must be a plain folder name that does not end in -api")
        self.name, self.root = name, Path(root)
        self.task_dir = self.root / "data" / name
        self.api_dir = self.root / "data" / f"{name}-api"
        self.intake = self.task_dir / "intake"
        self.task_yaml = self.root / "tasks" / f"{name}.yaml"
        self.lock = self.intake / "task.lock.json"
        self.records = self.intake / "records.jsonl"
        self.candidates = self.intake / "golden_candidates.jsonl"
        self.review = self.intake / "review.jsonl"
        self.kaggle_configs = self.intake / "kaggle_configs.json"

    # --- shared helpers ---------------------------------------------------------------------------------
    def kind(self) -> str:
        if (self.task_dir / "slot_types.txt").exists():
            return "frames"
        if (self.task_dir / "schema.json").exists():
            return "json"
        return "labels"

    def schema(self) -> dict:
        k = self.kind()
        if k == "frames":
            return {"intents": set(_lines(self.task_dir / "intents.txt")),
                    "slot_types": set(_lines(self.task_dir / "slot_types.txt"))}
        if k == "json":
            return json.loads((self.task_dir / "schema.json").read_text(encoding="utf-8"))
        return {"labels": set(_lines(self.task_dir / "labels.txt"))}

    def frozen_files(self) -> list[Path]:
        k = self.kind()
        names = ["intents.txt", "slot_types.txt"] if k == "frames" else ["schema.json"] if k == "json" else ["labels.txt"]
        return [self.task_yaml, *(self.task_dir / n for n in names), self.task_dir / "student_system.txt"]

    def load_records(self) -> list[dict]:
        return gd.read_jsonl(self.records)

    def run_name(self, opts: Options) -> str:
        short = opts.student_model.rsplit("/", 1)[-1].lower()
        return f"sft-{self.name}-{short}"

    def job(self) -> str:
        return f"mikan-distil-{self.name}"[:50]

    # --- 1. ingest --------------------------------------------------------------------------------------
    def ingest(self, opts: Options) -> str:
        info_path = self.intake / "ingest.json"
        sources = {str(p): _sha256_file(p) for p in [*opts.logs, *opts.requests]}
        if info_path.exists():
            info = json.loads(info_path.read_text())
            if opts.logs and info["sources"] != sources:
                raise ValueError(f"{self.task_dir} was built from other log files; use a new --name")
            return f"ingest: done earlier ({info['records']} records, group {info['group']})"
        if not opts.logs:
            raise ValueError("no log files given")
        requests = read_requests(opts.requests) if opts.requests else None
        calls, stats = read_logs(opts.logs, requests)
        groups = group_calls(calls)
        if not groups:
            raise ValueError("no usable calls in the logs: " + json.dumps(stats.as_dict()))
        scrubber = Scrubber(opts.scrub)
        listing = [{"group": f"g{i}", **g.summary(), "template_head": scrubber.scrub(g.template_head)}
                   for i, g in enumerate(groups, 1)]
        _write_json(self.intake / "groups.json", listing)
        chosen = self._choose(groups, opts.group, listing)

        kept, seen, collapsed = [], set(), 0
        for r in chosen.records:
            text, output = scrubber.scrub_record(r["text"], r["output"])
            key = normalize_text(text)
            if key in seen:  # inputs that differed only in personal data
                collapsed += 1
                continue
            seen.add(key)
            kept.append({"id": item_id(chosen.key, text), "text": text, "output": output, "truncated": r["truncated"]})
        _write_jsonl(self.records, kept)
        _write_json(self.intake / "scrub_report.json", scrubber.report.as_dict())
        info = {"sources": sources, "read": stats.as_dict(), "group": chosen.key, "groups": len(groups),
                "records": len(kept), "collapsed_after_scrub": collapsed, **chosen.summary(),
                "template_head": scrubber.scrub(chosen.template_head)}
        _write_json(info_path, info)
        return (f"ingest: {stats.calls} calls ({dict(stats.formats)}), {len(groups)} group(s); group {chosen.key}: "
                f"{len(kept)} records after {chosen.duplicates} duplicates; scrubbed "
                f"{scrubber.report.items_changed} items {dict(scrubber.report.entities)}")

    @staticmethod
    def _choose(groups, wanted: str | None, listing: list[dict]):
        if wanted is None:
            if len(groups) == 1:
                return groups[0]
            table = "\n".join(f"  {x['group']}  {x['key']}  n={x['n']:<6} {x['template_head'][:70]}" for x in listing)
            raise Wait(f"the logs hold {len(groups)} tasks; choose one with --group:\n{table}")
        for i, g in enumerate(groups, 1):
            if wanted in (f"g{i}", g.key):
                return g
        raise ValueError(f"no group {wanted!r}; see groups.json")

    # --- 2. infer ---------------------------------------------------------------------------------------
    def infer(self, opts: Options) -> str:
        if self.task_yaml.exists():
            return f"infer: {self.task_yaml} exists"
        records = self.load_records()
        result = infer([r["output"] for r in records])
        if result["kind"] == "unsupported":
            raise ValueError(f"cannot infer a task: {result['reason']}")
        self.task_dir.mkdir(parents=True, exist_ok=True)
        if result["kind"] == "frames":
            (self.task_dir / "intents.txt").write_text("\n".join(result["intents"]) + "\n", encoding="utf-8")
            (self.task_dir / "slot_types.txt").write_text("\n".join(result["slot_types"]) + "\n", encoding="utf-8")
            flagged = {"intents": rare(result["intents"]), "slot_types": rare(result["slot_types"])}
            sizes = {k: len(result[k]) for k in ("intents", "slot_types")}
        elif result["kind"] == "json":
            (self.task_dir / "schema.json").write_text(
                json.dumps(result["schema"], indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            flagged = {k: rare(v) for k, v in result.get("enums", {}).items() if rare(v)}
            sizes = {"properties": len(result["schema"].get("properties", {})),
                     "enums": len(result.get("enums", {}))}
        else:
            (self.task_dir / "labels.txt").write_text("\n".join(result["labels"]) + "\n", encoding="utf-8")
            flagged = {"labels": rare(result["labels"])}
            sizes = {"labels": len(result["labels"])}
        system = opts.student_system or DEFAULT_SYSTEMS[result["kind"]]
        (self.task_dir / "student_system.txt").write_text(system.strip() + "\n", encoding="utf-8")
        _write_json(self.intake / "inference.json", {**result, "rare": flagged})
        source = opts.label_source or (
            "golden set sampled from the logs, simulated review against reference answers"
            if opts.reference else "golden set sampled from the logs, every answer reviewed by a person")
        self.task_yaml.parent.mkdir(parents=True, exist_ok=True)
        self.task_yaml.write_text(draft_yaml(self.name, result, len(records), source, opts.delta), encoding="utf-8")
        msg = f"infer: {result['kind']} task {sizes}, {result['invalid']} invalid replies; draft {self.task_yaml}"
        if any(flagged.values()):
            msg += f"; seen fewer than 3 times: {flagged}"
        return msg

    # --- 3. freeze --------------------------------------------------------------------------------------
    def freeze(self) -> str:
        from ..tasks import TaskConfig

        if self.lock.exists():
            lock = json.loads(self.lock.read_text())
            for name, sha in lock["files"].items():
                path = self.root / name
                if not path.exists() or _sha256_file(path) != sha:
                    raise ValueError(f"{name} changed after the task was frozen ({self.lock}); a frozen task "
                                     "cannot change. Start a new --name to change it")
            return "freeze: verified"
        try:
            TaskConfig.load(self.task_yaml)
        except (TypeError, ValueError) as e:
            raise Wait(f"check the inferred lists in {self.task_dir}/, set delta in {self.task_yaml}, then rerun "
                       f"({e})") from None
        files = {str(p.relative_to(self.root)): _sha256_file(p) for p in self.frozen_files()}
        _write_json(self.lock, {"files": files, "frozen": datetime.now(timezone.utc).isoformat(timespec="seconds")})
        return f"freeze: {self.task_yaml} frozen (sha256 {files[str(self.task_yaml.relative_to(self.root))][:12]})"

    # --- 4. sample --------------------------------------------------------------------------------------
    def sample(self, opts: Options) -> str:
        if self.candidates.exists():
            return f"sample: done earlier ({len(gd.read_jsonl(self.candidates))} candidates)"
        from ..tasks import TaskConfig

        task = TaskConfig.load(self.task_yaml)
        records, kind, schema = self.load_records(), self.kind(), self.schema()
        disagreement = opts.disagreement if opts.disagreement is not None else ASSUMED_DISAGREEMENT[kind]
        size = gd.sample_size(disagreement, task.delta, opts.true_diff, task.power, task.confidence,
                              len(records), opts.max_golden_share)
        chosen = gd.stratified_sample(records, size["n"], lambda r: gd.stratum(r["output"], kind, schema), task.seed)
        _write_jsonl(self.candidates, chosen)
        _write_json(self.intake / "golden_sample.json", size)
        msg = f"sample: {len(chosen)} golden candidates (power needs {size['required']} at "
        msg += f"{disagreement:.0%} assumed disagreement)"
        if size["capped"]:
            msg += f"; capped at {opts.max_golden_share:.0%} of the items, min detectable margin " \
                   f"{100 * size['min_detectable_margin']:.2f} points"
        return msg

    # --- 5. review --------------------------------------------------------------------------------------
    def do_review(self, opts: Options, read=input) -> str:
        candidates, kind, schema = gd.read_jsonl(self.candidates), self.kind(), self.schema()
        counts = gd.review_counts(candidates, self.review)
        if counts["pending"] and opts.reference is not None:
            ref = gd.load_reference(opts.reference, kind, schema)
            counts = gd.review(candidates, self.review, kind, schema, reference=ref,
                               reviewer=f"reference:{_sha256_file(opts.reference)[:12]}")
        elif counts["pending"] and opts.interactive:
            counts = gd.review(candidates, self.review, kind, schema, read=read)
        if counts["pending"]:
            raise Wait(f"{counts['pending']} of {counts['candidates']} golden candidates still need review: "
                       f"run `mikan golden review --name {self.name}`, then rerun")
        return (f"review: {counts['accepted']} accepted, {counts['fixed']} fixed, {counts['skipped']} skipped "
                f"of {counts['candidates']}")

    # --- 6. build ---------------------------------------------------------------------------------------
    def build(self, opts: Options) -> str:
        golden_path = self.task_dir / "golden.jsonl"
        if golden_path.exists():
            return "build: done earlier"
        kind, schema = self.kind(), self.schema()
        records = {r["id"]: r for r in self.load_records()}
        candidates = gd.read_jsonl(self.candidates)
        decisions = {d["id"]: d for d in gd.read_jsonl(self.review)}

        def row(rec: dict, gold) -> dict:
            if kind == "frames":
                return {"id": rec["id"], "text": rec["text"], "label": gold["intent"], "frame": gold}
            if kind == "json":
                return {"id": rec["id"], "text": rec["text"], "json": gold}
            return {"id": rec["id"], "text": rec["text"], "label": gold}

        golden = [row(records[c["id"]], decisions[c["id"]]["gold"]) for c in candidates
                  if decisions[c["id"]]["decision"] in ("accepted", "fixed")]
        held_out = {c["id"] for c in candidates}  # skipped candidates stay out of training too
        pool, invalid = [], 0
        for rid in sorted(set(records) - held_out):
            gold = gd.check_answer(records[rid]["output"], kind, schema)
            if gold is None:
                invalid += 1
                continue
            pool.append(row(records[rid], gold))  # val is scored against the logged answer
        random.Random(opts.seed).shuffle(pool)
        n_val = min(opts.max_val, round(len(pool) * opts.val_frac))
        val, train = pool[:n_val], pool[n_val:]

        _write_jsonl(golden_path, golden)
        _write_jsonl(self.task_dir / "val.jsonl", val)
        _write_jsonl(self.task_dir / "train.jsonl", train)
        for split, rows in (("train", train), ("val", val), ("golden", golden)):
            _write_jsonl(self.api_dir / f"{split}_preds.jsonl",
                         [{"id": r["id"], "pred": records[r["id"]]["output"]} for r in rows])
        manifest = {"source": "logs", "group": json.loads((self.intake / "ingest.json").read_text())["group"],
                    "counts": {"train": len(train), "val": len(val), "golden": len(golden),
                               "dropped_invalid_replies": invalid, "golden_skipped": len(held_out) - len(golden)},
                    "seed": opts.seed, "val_scored_against": "logged API replies (checkpoint selection only)",
                    "golden_labels": "reviewed (accepted or fixed), never unreviewed API replies"}
        _write_json(self.task_dir / "manifest.json", manifest)
        return f"build: train {len(train)}, val {len(val)}, golden {len(golden)} ({invalid} invalid replies dropped)"

    # --- 7. train ---------------------------------------------------------------------------------------
    def student_preds_path(self, opts: Options) -> Path:
        if opts.student_preds is not None:
            return Path(opts.student_preds)
        return self.root / "runs" / "kaggle" / self.job() / "runs" / self.run_name(opts) / "golden_preds.jsonl"

    def train(self, opts: Options) -> str:
        preds = self.student_preds_path(opts)
        if preds.exists():
            return f"train: student predictions found ({preds})"
        cfg = [{"name": self.run_name(opts), "gpu": 0, "model": opts.student_model, "task": self.name,
                "teacher_dir": f"{self.name}-api", "targets": "teacher", "eval_batch": 96}]
        _write_json(self.kaggle_configs, cfg)
        cfgs = self.kaggle_configs.relative_to(self.root)
        raise Wait(
            "train the student, then rerun (or pass --student-preds):\n"
            f"  uv run python -m mikan.train.kaggle_job push --configs {cfgs} --job {self.job()} "
            f"--data {self.name},{self.name}-api\n"
            f"  uv run python -m mikan.train.kaggle_job pull --job {self.job()}")

    # --- 8. report --------------------------------------------------------------------------------------
    def report(self, opts: Options) -> str:
        from ..eval.data import align_for_task
        from ..eval.report import evaluate, write_report
        from ..tasks import TaskConfig

        task = TaskConfig.load(self.task_yaml)
        golden = gd.read_jsonl(self.task_dir / "golden.jsonl")
        preds = {"api": gd.read_jsonl(self.api_dir / "golden_preds.jsonl"),
                 "student": gd.read_jsonl(self.student_preds_path(opts))}
        al = align_for_task(task, golden, preds)
        result = evaluate(al, task, a="api", b="student")
        out = self.root / "reports" / self.name / self.student_preds_path(opts).parent.name
        json_path, md_path = write_report(result, out)
        p = result["primary"]
        return (f"report: {result['decision']}: {p['metric']} api - student = {100 * p['estimate']:.2f} pts, "
                f"CI [{100 * p['low']:.2f}, {100 * p['high']:.2f}], delta = {100 * task.delta:.2f}; {md_path}")

    # --- driver -----------------------------------------------------------------------------------------
    def run(self, opts: Options, log=print, read=input) -> int:
        steps = [lambda: self.ingest(opts), lambda: self.infer(opts), self.freeze, lambda: self.sample(opts),
                 lambda: self.do_review(opts, read), lambda: self.build(opts), lambda: self.train(opts),
                 lambda: self.report(opts)]
        for step in steps:
            try:
                log(step())
            except Wait as w:
                log(f"waiting: {w}")
                return WAIT
        return DONE

