"""``mikan monitor``: check scrubbed shadow logs for agreement drop and input/output drift."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..eval.data import read_jsonl
from ..tasks import TaskConfig
from .drift import MAX_WINDOWS, WINDOW
from .report import load_shadow_log, monitor_report, write_monitor_report


def cmd_monitor(args: argparse.Namespace) -> int:
    task = TaskConfig.load(args.task)
    shadow = load_shadow_log(*args.shadow)
    ref_rows = read_jsonl(args.ref)
    route_data = json.loads(Path(args.route).read_text(encoding="utf-8")) if args.route else None
    if route_data and route_data.get("task_sha256") and route_data["task_sha256"] != task.sha256:
        raise ValueError("the route file was calibrated for a different version of the task config")
    ref_preds = read_jsonl(args.ref_preds) if args.ref_preds else None

    res = monitor_report(
        shadow,
        task,
        ref_rows,
        route_data=route_data,
        ref_preds=ref_preds,
        baseline=args.baseline,
        system_baseline=args.system_baseline,
        alpha=args.alpha,
        window=args.window,
        max_windows=args.max_windows,
        n_perm=args.permutations,
        seed=args.seed,
    )
    refresh_path = write_monitor_report(
        res,
        shadow,
        args.out,
        task_slug=args.task.stem,
        always_write_refresh=args.always_refresh,
    )
    ss = res["sequential_student"]
    dr = res["drift"]
    untested = "" if dr["tested"] else f" (not tested: fewer than {dr['window']} samples)"
    print(
        f"monitor: {res['status']}: student disagreement {100 * ss['rate']:.2f}% "
        f"(p0 {100 * ss['baseline']:.2f}%, e={ss['e_value']:.3g}, thresh={ss['threshold']:.1f}), "
        f"drift={','.join(dr['triggered']) or 'none'}{untested}; wrote {args.out}/monitor.md"
    )
    if refresh_path is not None:
        print(f"refresh log: {refresh_path} ({len(shadow)} scrubbed pairs)")
    if res["trigger_reeval"] and args.fail_on_alert:
        return 4
    return 0


def add_parser(sub) -> None:
    m = sub.add_parser("monitor", help="check shadow logs for agreement drop and input/output drift")
    m.add_argument("--task", required=True, type=Path, help="task config YAML")
    m.add_argument("--shadow", required=True, nargs="+", type=Path,
                   help="shadow JSONL written by mikan-router, one file per replica")
    m.add_argument("--ref", required=True, type=Path, help="reference dataset JSONL (e.g. data/<task>/val.jsonl)")
    m.add_argument("--ref-preds", type=Path, help="API answers to the reference items ({id, pred}): adds the output-mix check")
    m.add_argument("--route", type=Path, help="frozen route.json: baselines from its calibration")
    m.add_argument("--baseline", type=float, help="highest healthy student-API disagreement (default: from --route)")
    m.add_argument("--system-baseline", type=float, help="highest healthy routed-system disagreement (default: from --route)")
    m.add_argument("--alpha", type=float, default=0.05, help="chance of any false alarm over the life of the log")
    m.add_argument("--window", type=int, default=WINDOW, help="samples per drift window (keep fixed for a log)")
    m.add_argument("--max-windows", type=int, default=MAX_WINDOWS, help="drift windows planned for a log (keep fixed)")
    m.add_argument("--permutations", type=int, help="permutations per drift test (default: enough for alpha)")
    m.add_argument("--seed", type=int, default=0)
    m.add_argument("--out", required=True, type=Path, help="output report directory")
    m.add_argument("--always-refresh", action="store_true", help="write refresh_logs.jsonl even when OK")
    m.add_argument("--fail-on-alert", action="store_true", help="exit with code 4 when ALERT triggers")
    m.set_defaults(func=cmd_monitor)
