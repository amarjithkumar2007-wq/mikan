"""``mikan route calibrate | report``: choose the threshold, then test student + fallback as one system."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..eval.data import align_for_task, load_labels, read_jsonl
from ..eval.report import evaluate, write_report
from ..tasks import TaskConfig
from .calibrate import calibrate, cost, file_sha256, system_predictions, write_route
from .rule import AGGREGATES


def task_schema(task: TaskConfig) -> dict:
    if task.kind == "frames":
        return {"kind": "frames", "intents": load_labels(task.labels_file),
                "slot_types": load_labels(task.slot_types_file)}
    if task.kind == "json":
        return {"kind": "json", "schema": json.loads(Path(task.schema_file).read_text(encoding="utf-8"))}
    return {"kind": "labels", "labels": load_labels(task.labels_file)}


def cmd_calibrate(args: argparse.Namespace) -> int:
    task = TaskConfig.load(args.task)
    target = args.target if args.target is not None else task.delta / 2
    aggregates = tuple(a for a in args.aggregates.split(",") if a)
    route = calibrate(read_jsonl(args.scored), read_jsonl(args.teacher), task_schema(task), target, aggregates)
    meta = {"task": str(args.task), "task_sha256": task.sha256, "calibration_scored": str(args.scored),
            "calibration_scored_sha256": file_sha256(args.scored), "score_source": args.score_source}
    write_route(route, args.out, meta)
    c = route["calibration"]
    print(f"route: aggregate {route['aggregate']}, threshold {route['threshold']:.6g}; on {c['n']} calibration items "
          f"{100 * c['escalated_share']:.1f}% escalated, system-teacher disagreement "
          f"{100 * c['system_disagreement']:.2f}% (target {100 * target:.2f}%, student alone "
          f"{100 * c['student_alone_disagreement']:.2f}%); wrote {args.out}")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    task = TaskConfig.load(args.task)
    route = json.loads(Path(args.route).read_text())
    if route.get("task_sha256") != task.sha256:
        raise ValueError("the route file was calibrated for a different version of the task config")
    gold, teacher, scored = read_jsonl(args.gold), read_jsonl(args.teacher), read_jsonl(args.scored)
    system, counts = system_predictions(scored, teacher, task_schema(task), route)
    student = [{"id": r["id"], "pred": r["pred"]} for r in scored]
    al = align_for_task(task, gold, {"teacher": teacher, "system": system, "student": student})
    out = Path(args.out)
    sys_result = evaluate(al, task, a="teacher", b="system")
    alone = evaluate(al, task, a="teacher", b="student")
    write_report(sys_result, out / "system")
    write_report(alone, out / "student-alone")
    money = cost(counts["escalated_share"], args.student_cost, args.api_cost)
    summary = {
        "route_file": str(args.route), "route_sha256": file_sha256(args.route),
        "aggregate": route["aggregate"], "threshold": route["threshold"],
        "calibration": route["calibration"], "golden_routing": counts, "cost_per_1k_calls": money,
        "system": {"decision": sys_result["decision"], **{k: sys_result["primary"][k] for k in ("estimate", "low", "high")}},
        "student_alone": {"decision": alone["decision"], **{k: alone["primary"][k] for k in ("estimate", "low", "high")}},
        "delta": task.delta, "target_disagreement": route["target_disagreement"],
    }
    (out / "routing.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (out / "routing.md").write_text(routing_md(summary, sys_result, alone), encoding="utf-8")

    def line(name: str, r: dict) -> str:
        p = r["primary"]
        return (f"{name}: {r['decision']}: {p['metric']} teacher - {name} = {100 * p['estimate']:.2f} pts, "
                f"CI [{100 * p['low']:.2f}, {100 * p['high']:.2f}], delta = {100 * task.delta:.2f}")
    print(line("system", sys_result))
    print(line("student", alone))
    print(f"golden: {counts['escalated']} of {counts['n']} calls escalated ({100 * counts['escalated_share']:.1f}%)"
          + (f"; cost {money['system_per_1k']:.4f} vs API {money['api_per_1k']:.4f} $ per 1k calls "
             f"({100 * money['system_vs_api']:.0f}% of the API)" if money else ""))
    print(f"wrote {out}/routing.md, system/ and student-alone/")
    return 0


def routing_md(s: dict, sys_result: dict, alone: dict) -> str:
    c, g, m = s["calibration"], s["golden_routing"], s["cost_per_1k_calls"]

    def row(name: str, r: dict) -> str:
        p = r["primary"]
        acc = r["summary"][r["systems"]["b"]]["accuracy"]
        return (f"| {name} | {100 * acc:.2f} | {100 * p['estimate']:.2f} [{100 * p['low']:.2f}, {100 * p['high']:.2f}] "
                f"| {r['decision']} |")

    lines = [
        "# Student + fallback routing",
        "",
        f"Route file `{s['route_file']}` (sha256 `{s['route_sha256'][:12]}`): aggregate `{s['aggregate']}`, "
        f"threshold {s['threshold']:.6g}, margin δ = {100 * s['delta']:.2f} points.",
        "",
        "| System | Accuracy (%) | Teacher − system [95% CI] | Decision |",
        "|---|---|---|---|",
        row("student + fallback", sys_result),
        row("student alone", alone),
        "",
        f"Teacher accuracy {100 * sys_result['summary']['teacher']['accuracy']:.2f}%.",
        "",
        "## Routing",
        "",
        f"- Calibration ({c['n']} items, teacher agreement only): {100 * c['escalated_share']:.1f}% escalated, "
        f"system-teacher disagreement {100 * c['system_disagreement']:.2f}% against the target "
        f"{100 * s['target_disagreement']:.2f}% "
        f"(student alone {100 * c['student_alone_disagreement']:.2f}%).",
        f"- Golden: {g['escalated']} of {g['n']} calls escalated ({100 * g['escalated_share']:.1f}%); "
        f"{g['student_invalid']} student answers were invalid and always escalated.",
    ]
    if m:
        lines.append(f"- Cost per 1k calls: system {m['system_per_1k']:.4f} $ (student on every call + API on the "
                     f"escalated ones) vs API alone {m['api_per_1k']:.4f} $, {100 * m['system_vs_api']:.0f}% of the API.")
    lines += ["", "Full reports: `system/report.md` and `student-alone/report.md`.", ""]
    return "\n".join(lines)


def cmd_config(args: argparse.Namespace) -> int:
    """Write the Go router's config from the frozen task, route file, student prompt and (for tasks built from
    logs) the wrapper lines the ingest stripped, so nothing that was evaluated is copied by hand."""
    from ..serve.plan import constraint
    from ..train.examples import student_system, task_kind

    task = TaskConfig.load(args.task)
    route = json.loads(Path(args.route).read_text(encoding="utf-8"))
    if route.get("task_sha256") != task.sha256:
        print(f"error: {args.route} was calibrated for another version of {args.task}")
        return 2
    if Path(args.out).exists() and not args.force:
        print(f"error: {args.out} exists (pass --force to replace it)")
        return 2
    data = Path(args.data) if args.data else Path(task.schema_file if task.kind == "json" else task.labels_file).parent
    kind = task_kind(data)
    prefix = suffix = ""
    if args.ingest:
        w = json.loads(Path(args.ingest).read_text(encoding="utf-8")).get("wrapper_stripped") or {}
        prefix, suffix = w.get("prefix", ""), w.get("suffix", "")
    if args.shadow_rate < 0 or args.shadow_rate > 1:
        print("error: --shadow-rate must be between 0 and 1")
        return 2
    if args.shadow_rate > 0 and not args.shadow_log:
        print("error: --shadow-log is required when --shadow-rate > 0")
        return 2
    cfg = {
        "listen": args.listen,
        "task": task_schema(task),
        "route": {"aggregate": route["aggregate"], "threshold": route["threshold"]},
        "student": {"url": args.student_url, "model": args.student_model, "system": student_system(data, kind),
                    "structured_outputs": constraint(data), "stop_tokens": [t for t in args.stop_tokens.split(",") if t],
                    "input_prefix": prefix, "input_suffix": suffix},
        "upstream": {"url": args.upstream_url, "max_retries": 2,
                     **({"api_key_env": args.upstream_key_env} if args.upstream_key_env else {})},
        **({"shadow": {"rate": args.shadow_rate, "log_path": str(args.shadow_log)}} if args.shadow_rate > 0 else {}),
        "provenance": {"task": str(args.task), "task_sha256": task.sha256, "route": str(args.route),
                       "route_sha256": file_sha256(args.route), "score_source": route.get("score_source")},
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(cfg, indent=1, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(f"wrote {args.out}: {cfg['task']['kind']} task, {route['aggregate']} >= {route['threshold']:.6g}")
    return 0


def add_parser(sub) -> None:
    r = sub.add_parser("route", help="fallback routing: calibrate a threshold, test student + fallback")
    rs = r.add_subparsers(dest="route_cmd", required=True)
    c = rs.add_parser("calibrate", help="choose aggregate and threshold on calibration items; writes a frozen route file")
    c.add_argument("--task", required=True, type=Path, help="task config YAML")
    c.add_argument("--scored", required=True, type=Path, help="student calibration answers {id, pred, token_logprobs}")
    c.add_argument("--teacher", required=True, type=Path, help="teacher (API) answers {id, pred}, may hold more ids")
    c.add_argument("--target", type=float, help="max system-teacher disagreement on calibration (default delta / 2)")
    c.add_argument("--aggregates", default=",".join(AGGREGATES), help="aggregates to try")
    c.add_argument("--score-source", default="unspecified", help="where the scores come from (they must come from "
                                                                  "the same serving setup that will apply the threshold)")
    c.add_argument("--out", required=True, type=Path, help="route file to write (refuses to overwrite)")
    c.set_defaults(func=cmd_calibrate)
    p = rs.add_parser("report", help="pre-registered test of student + fallback on golden, with the frozen route")
    p.add_argument("--task", required=True, type=Path)
    p.add_argument("--gold", required=True, type=Path)
    p.add_argument("--teacher", required=True, type=Path, help="teacher (API) golden answers")
    p.add_argument("--scored", required=True, type=Path, help="student golden answers with token_logprobs")
    p.add_argument("--route", required=True, type=Path)
    p.add_argument("--student-cost", type=float, help="student $ per 1k calls")
    p.add_argument("--api-cost", type=float, help="API $ per 1k calls")
    p.add_argument("--out", required=True, type=Path)
    p.set_defaults(func=cmd_report)
    g = rs.add_parser("config", help="write the router config (router.json) from the frozen task and route file")
    g.add_argument("--task", required=True, type=Path)
    g.add_argument("--route", required=True, type=Path, help="frozen route file from `mikan route calibrate`")
    g.add_argument("--data", type=Path, help="task data dir (default: the folder of the task's labels file)")
    g.add_argument("--ingest", type=Path, help="intake/ingest.json of a task built from logs (wrapper lines)")
    g.add_argument("--student-url", required=True, help="OpenAI-compatible base URL of the student, e.g. http://student:8000/v1")
    g.add_argument("--student-model", required=True, help="model name the student server serves")
    g.add_argument("--upstream-url", required=True, help="OpenAI-compatible base URL of the API")
    g.add_argument("--upstream-key-env", help="env var holding the API key (default: pass the client's key on)")
    g.add_argument("--stop-tokens", default="<|im_end|>,<|endoftext|>", help="trailing tokens not scored")
    g.add_argument("--shadow-rate", type=float, default=0.0, help="share of eligible calls shadow-sampled to --shadow-log")
    g.add_argument("--shadow-log", type=Path, help="JSONL log path for scrubbed shadow pairs")
    g.add_argument("--listen", default=":8080")
    g.add_argument("--out", required=True, type=Path)
    g.add_argument("--force", action="store_true")
    g.set_defaults(func=cmd_config)
