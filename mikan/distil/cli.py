"""Command line: ``mikan distil | logs | golden review | route calibrate | route report``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ..intake.logs import group_calls, read_logs, read_requests
from ..scrub import BACKENDS, Scrubber
from .workspace import DONE, Options, Wait, Workspace


def _text_or_file(value: str | None) -> str | None:
    if value and value.startswith("@"):
        return Path(value[1:]).read_text(encoding="utf-8")
    return value


def _cmd_distil(args: argparse.Namespace) -> int:
    opts = Options(
        logs=args.logs, requests=args.requests or [], group=args.group, scrub=args.scrub, delta=args.delta,
        student_system=_text_or_file(args.student_system), label_source=args.label_source,
        disagreement=args.disagreement, true_diff=args.true_diff, max_golden_share=args.max_golden_share,
        val_frac=args.val_frac, max_val=args.max_val, reference=args.reference,
        interactive=args.review and sys.stdin.isatty(), student_model=args.student, student_preds=args.student_preds,
        seed=args.seed,
    )
    return Workspace(args.name, args.root).run(opts)


def _cmd_logs(args: argparse.Namespace) -> int:
    """Read and group logs without writing anything: shows which tasks a log file holds."""
    calls, stats = read_logs(args.logs, read_requests(args.requests) if args.requests else None)
    scrubber = Scrubber(args.scrub)
    groups = [{"group": f"g{i}", **g.summary(), "template_head": scrubber.scrub(g.template_head)}
              for i, g in enumerate(group_calls(calls), 1)]
    print(json.dumps({"read": stats.as_dict(), "groups": groups}, indent=2, ensure_ascii=False))
    return 0


def _cmd_review(args: argparse.Namespace) -> int:
    ws = Workspace(args.name, args.root)
    if not ws.candidates.exists():
        raise ValueError(f"no golden candidates in {ws.intake}; run `mikan distil` first")
    ws.freeze()  # refuses if the task changed after freezing
    opts = Options(logs=[], requests=[], reference=args.reference, interactive=args.reference is None)
    try:
        print(ws.do_review(opts))
    except Wait as w:
        print(f"stopped: {w}")
        return 3
    print(f"done; rerun `mikan distil ... --name {args.name}` to continue")
    return DONE


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="mikan", description="Distil a model from your own API logs")
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("distil", help="logs to PASS/FAIL report; rerun to resume after each stop",
                       description="Runs ingest, infer, freeze, sample, review, build, train, report. Stops with "
                                   "exit code 3 when it needs you (choose a group, set delta, review, train); "
                                   "rerun the same command to continue.")
    d.add_argument("logs", nargs="*", type=Path, help="log files (JSONL); needed on the first run")
    d.add_argument("--name", required=True, help="task name: data/<name>/, tasks/<name>.yaml")
    d.add_argument("--root", type=Path, default=Path("."), help="folder holding data/, tasks/, runs/, reports/")
    d.add_argument("--requests", nargs="*", type=Path, help="batch input files, for batch result logs")
    d.add_argument("--group", help="which task in the logs (g1, g2, ... or the group key)")
    d.add_argument("--scrub", choices=BACKENDS, default="regex", help="personal-data scrubbing backend")
    d.add_argument("--delta", type=float, help="non-inferiority margin; set here, or later in the draft config")
    d.add_argument("--student-system", help="student system prompt, or @file (default: a generic one per kind)")
    d.add_argument("--label-source", help="how golden labels were made, printed in the report")
    d.add_argument("--disagreement", type=float,
                   help="assumed API-student disagreement for sizing the golden set (default 0.15 labels, 0.25 frames)")
    d.add_argument("--true-diff", type=float, default=0.0, help="assumed true gap for sizing")
    d.add_argument("--max-golden-share", type=float, default=0.3, help="largest share of items used for golden")
    d.add_argument("--val-frac", type=float, default=0.1)
    d.add_argument("--max-val", type=int, default=2000)
    d.add_argument("--reference", type=Path, help="scripted review from reference answers ({text, label|frame})")
    d.add_argument("--review", action="store_true", help="review golden candidates in this terminal")
    d.add_argument("--student", default="Qwen/Qwen3-0.6B", help="student base model for the training config")
    d.add_argument("--student-preds", type=Path, help="student golden predictions, if not trained via kaggle_job")
    d.add_argument("--seed", type=int, default=0)
    d.set_defaults(func=_cmd_distil)

    g = sub.add_parser("logs", help="show the tasks (template groups) in log files; writes nothing")
    g.add_argument("logs", nargs="+", type=Path)
    g.add_argument("--requests", nargs="*", type=Path)
    g.add_argument("--scrub", choices=BACKENDS, default="regex")
    g.set_defaults(func=_cmd_logs)

    from ..route.cli import add_parser as add_route_parser
    from ..monitor.cli import add_parser as add_monitor_parser

    add_route_parser(sub)
    add_monitor_parser(sub)

    r = sub.add_parser("golden", help="golden-set tools")
    rs = r.add_subparsers(dest="golden_cmd", required=True)
    rv = rs.add_parser("review", help="accept or fix each golden candidate; progress is saved as you go")
    rv.add_argument("--name", required=True)
    rv.add_argument("--root", type=Path, default=Path("."))
    rv.add_argument("--reference", type=Path, help="decide from reference answers instead of asking")
    rv.set_defaults(func=_cmd_review)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
