"""Shadow-log monitoring report and refresh-set export.

``alpha`` bounds the chance of any false alarm over the life of one log (one deployed model and reference), however
often the report is run: a quarter for each agreement test and half for the drift windows. After a retrain, start a
new log. Keep ``alpha``, ``window`` and ``max_windows`` fixed while a log lives.
"""

from __future__ import annotations

import json
import shlex
from datetime import datetime, timezone
from pathlib import Path

from ..route.calibrate import same_answer
from ..route.cli import task_schema
from ..scrub import Scrubber
from ..tasks import TaskConfig
from .drift import MAX_WINDOWS, WINDOW, windowed_drift
from .sequential import sequential_test, upper_bound


def load_shadow_log(*paths: Path | str) -> list[dict]:
    """Load scrubbed shadow pairs written by ``mikan-router``, one file per replica, in time order."""
    rows = []
    for path in paths:
        lines = Path(path).read_text(encoding="utf-8").split("\n")
        for i, line in enumerate(lines, 1):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError as e:
                if i == len(lines):
                    break  # the router is still writing this line
                raise ValueError(f"{path}:{i}: invalid JSON ({e})") from None
            for key in ("text", "student_pred", "api_pred"):
                if key not in r:
                    raise ValueError(f"{path}: line {i} missing {key!r}")
            rows.append(r)
    if not rows:
        raise ValueError(f"{', '.join(map(str, paths))}: shadow log is empty")
    if len(paths) > 1:
        rows.sort(key=lambda r: _when(r))
    return rows


def _when(row: dict) -> datetime:
    if "ts" not in row:
        raise ValueError("shadow rows need 'ts' to merge several logs")
    return datetime.fromisoformat(row["ts"])


def _baseline(given: float | None, flag: str, route_data: dict | None, key: str, alpha: float) -> tuple[float, float]:
    """The null disagreement rate and the alpha left for the test.

    A given rate is taken as known. A calibrated one is an estimate, so its upper confidence bound is used and half
    of ``alpha`` pays for the chance that the true rate lies above it.
    """
    if given is not None:
        return given, alpha
    cal = (route_data or {}).get("calibration", {})
    if key not in cal or "n" not in cal:
        raise ValueError(f"no baseline disagreement rate: pass --route with a calibrated route file, or {flag}")
    return upper_bound(round(cal[key] * cal["n"]), cal["n"], alpha / 2), alpha / 2


def monitor_report(
    shadow: list[dict],
    task: TaskConfig,
    ref_rows: list[dict],
    *,
    route_data: dict | None = None,
    ref_preds: list[dict] | None = None,
    baseline: float | None = None,
    system_baseline: float | None = None,
    alpha: float = 0.05,
    window: int = WINDOW,
    max_windows: int = MAX_WINDOWS,
    n_perm: int | None = None,
    seed: int = 0,
) -> dict:
    """Run sequential agreement tests and input/output drift checks on shadow pairs."""
    if not shadow:
        raise ValueError("shadow log is empty")
    if not ref_rows:
        raise ValueError("reference data is empty")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")

    schema = task_schema(task)
    disagrees = [not same_answer(str(r["student_pred"]), str(r["api_pred"]), schema) for r in shadow]
    kept_flags = [r.get("route", "student") == "student" for r in shadow]
    sys_disagrees = [d and kept for d, kept in zip(disagrees, kept_flags)]

    p0, a0 = _baseline(baseline, "--baseline", route_data, "student_alone_disagreement", alpha / 4)
    seq_student = sequential_test(disagrees, p0, alpha=a0)
    p0, a0 = _baseline(system_baseline, "--system-baseline", route_data, "system_disagreement", alpha / 4)
    seq_system = sequential_test(sys_disagrees, p0, alpha=a0)

    kept_n = sum(kept_flags)
    kept_bad = sum(d and kept for d, kept in zip(disagrees, kept_flags))
    escalation_share = (len(shadow) - kept_n) / len(shadow)

    scrubber = Scrubber("regex")  # the log is scrubbed; an unscrubbed reference would look different
    ref_texts = [scrubber.scrub(str(r["text"])) for r in ref_rows]
    live_texts = [str(r["text"]) for r in shadow]

    # The output mix is compared API against API: dataset labels differ from API answers without any drift.
    ref_pred_strs: list[str] | None = None
    if ref_preds is not None:
        by_id = {r["id"]: str(r["pred"]) for r in ref_preds}
        missing = [r["id"] for r in ref_rows if r["id"] not in by_id]
        if missing:
            raise ValueError(f"{len(missing)} reference items have no prediction, e.g. {missing[:3]}")
        ref_pred_strs = [by_id[r["id"]] for r in ref_rows]

    drift = windowed_drift(
        ref_texts,
        live_texts,
        ref_preds=ref_pred_strs,
        live_preds=[str(r["api_pred"]) for r in shadow],
        task_schema=schema,
        alpha=alpha / 2,
        window=window,
        max_windows=max_windows,
        n_perm=n_perm,
        seed=seed,
    )

    reasons: list[str] = []
    if seq_student.alarm:
        reasons.append("student_agreement_drop")
    if seq_system.alarm:
        reasons.append("system_agreement_drop")
    for name in drift["triggered"]:
        reasons.append(f"drift:{name}")

    return {
        "task": task.name,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_shadow": len(shadow),
        "n_reference": len(ref_rows),
        "alpha": alpha,
        "status": "ALERT" if reasons else "OK",
        "trigger_reeval": bool(reasons),
        "reasons": reasons,
        "routing": {
            "kept_n": kept_n,
            "kept_disagreements": kept_bad,
            "kept_disagreement_rate": kept_bad / kept_n if kept_n else 0.0,
            "escalation_share": escalation_share,
        },
        "sequential_student": seq_student.as_dict(),
        "sequential_system": seq_system.as_dict(),
        "drift": drift,
    }


def render_monitor_md(result: dict, task_slug: str = "task", refresh: Path | None = None) -> str:
    """Render the monitoring report in Markdown."""
    ss = result["sequential_student"]
    sy = result["sequential_system"]
    rt = result["routing"]
    dr = result["drift"]

    lines = [
        f"# Monitoring report: {result['task']}",
        "",
        f"- **Status:** **{result['status']}**"
        + (f" ({', '.join(result['reasons'])})" if result["reasons"] else ""),
        f"- **Trigger re-eval:** {'yes' if result['trigger_reeval'] else 'no'}",
        f"- **Shadow samples:** {result['n_shadow']} (against {result['n_reference']} reference items, α = {result['alpha']})",
        "",
        "## Sequential agreement tests",
        "",
        "| Stream | Disagreement | Anytime CI | Baseline p₀ | e-value | Threshold (1/α) | Alarm |",
        "|---|---|---|---|---|---|---|",
        f"| Student vs API | {100 * ss['rate']:.2f}% ({ss['disagreements']}/{ss['n']}) | "
        f"[{100 * ss['ci_low']:.2f}%, {100 * ss['ci_high']:.2f}%] | {100 * ss['baseline']:.2f}% | "
        f"{ss['e_value']:.3g} | {ss['threshold']:.1f} | {'YES' if ss['alarm'] else 'no'} |",
        f"| Routed system vs API | {100 * sy['rate']:.2f}% ({sy['disagreements']}/{sy['n']}) | "
        f"[{100 * sy['ci_low']:.2f}%, {100 * sy['ci_high']:.2f}%] | {100 * sy['baseline']:.2f}% | "
        f"{sy['e_value']:.3g} | {sy['threshold']:.1f} | {'YES' if sy['alarm'] else 'no'} |",
        "",
        f"- Escalated to API: {100 * rt['escalation_share']:.1f}%; kept-call disagreement: "
        f"{100 * rt['kept_disagreement_rate']:.2f}% ({rt['kept_disagreements']}/{rt['kept_n']}).",
        "",
        "## Input and output drift",
        "",
        f"Windows of {dr['window']} samples, each tested once at α = {dr['alpha_per_window']:.2g} "
        f"(Holm-adjusted over its checks): {dr['tested']} of at most {dr['max_windows']} tested, "
        f"{dr['untested_samples']} samples not tested.",
    ]
    if dr["exhausted"]:
        lines += ["", "**The planned windows are used up, so drift is no longer tested. Start a new shadow log.**"]
    if result["trigger_reeval"]:
        alarmed = [n for n, t in (("student", ss), ("routed system", sy)) if t["alarm"]]
        if alarmed:
            at = (ss if ss["alarm"] else sy)["strongest_start"]
            lines += ["", f"Agreement alarm ({', '.join(alarmed)}): the evidence is strongest from about sample {at}."]
    if dr["windows"]:
        lines += ["", "| Samples | Embedding (MMD²) | Cosine distance | Unseen terms | Embedding p | Median length | "
                  "Length p | Output mix TVD | Output p | Alarm |", "|---|---|---|---|---|---|---|---|---|---|"]
    for w in dr["windows"]:
        emb, lng, mix = w["embedding"], w["length"], w["label_mix"]
        lines.append(
            f"| {w['first']}–{w['last']} | {emb['mmd2']:.4g} | {emb['centroid_cosine_distance']:.4f} | "
            f"{100 * emb['oov_share']:.1f}% | {emb['adjusted_p']:.2g} | {lng['ref_median']:.0f} → "
            f"{lng['live_median']:.0f} | {lng['adjusted_p']:.2g} | "
            + (f"{mix['tvd']:.4f} | {mix['adjusted_p']:.2g}" if mix else "n/a | n/a")
            + f" | {', '.join(w['triggered']) or 'no'} |"
        )
    if result["trigger_reeval"]:
        lines += [
            "",
            "## Next action",
            "",
            "Refresh the golden set from the scrubbed shadow log and re-evaluate / retrain:",
            "",
            "```bash",
            f"uv run mikan distil {shlex.quote(str(refresh or 'refresh_logs.jsonl'))} --name {task_slug}-refresh",
            "```",
            "",
            "Then start a new shadow log for the retrained student.",
        ]
    lines.append("")
    return "\n".join(lines)


def write_monitor_report(
    result: dict,
    shadow: list[dict],
    out_dir: Path | str,
    *,
    task_slug: str = "task",
    always_write_refresh: bool = False,
) -> Path | None:
    """Write ``monitor.json``, ``monitor.md``, and (when triggered) ``refresh_logs.jsonl``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "monitor.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    refresh = out / "refresh_logs.jsonl"
    (out / "monitor.md").write_text(render_monitor_md(result, task_slug, refresh), encoding="utf-8")
    if not (result["trigger_reeval"] or always_write_refresh):
        refresh.unlink(missing_ok=True)  # one left from an earlier run would look current
        return None
    with refresh.open("w", encoding="utf-8") as f:
        for r in shadow:
            f.write(json.dumps({"input": r["text"], "output": r["api_pred"]}, ensure_ascii=False) + "\n")
    return refresh
