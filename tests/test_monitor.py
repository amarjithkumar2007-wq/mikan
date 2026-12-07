import json
from pathlib import Path

import numpy as np
import pytest

from mikan.distil.cli import main as mikan_main
from mikan.intake.logs import read_logs
from mikan.monitor import (
    check_drift,
    confidence_sequence,
    embedding_drift,
    holm_adjust,
    label_mix_drift,
    load_shadow_log,
    monitor_report,
    sequential_test,
    sequential_trajectory,
    upper_bound,
    windowed_drift,
)
from mikan.scrub import fixtures as scrub_fixtures
from mikan.tasks import TaskConfig


def test_sequential_edge_cases_and_bounds():
    r0 = sequential_test([], baseline=0.1, alpha=0.05)
    assert r0.e_value == 1.0 and not r0.alarm and (r0.ci_low, r0.ci_high) == (0.0, 1.0)

    r_zero = sequential_test([0] * 100, baseline=0.08, alpha=0.05)
    assert not r_zero.alarm and r_zero.ci_low == 0.0 and 0.0 < r_zero.ci_high < 0.15

    r_all = sequential_test([1] * 20, baseline=0.08, alpha=0.05)
    assert r_all.alarm and r_all.ci_high == 1.0 and r_all.ci_low > 0.5

    lo, hi = confidence_sequence(12, 100, alpha=0.05)
    assert 0.03 < lo < 0.12 < hi < 0.30


def test_sequential_controls_false_alarm_rate_under_repeated_looks():
    """Phase 8 exit property: repeated looks under H0 must respect P(any alarm) <= alpha."""
    rng = np.random.default_rng(42)
    p0 = 0.08
    alpha = 0.05
    n_streams = 300
    n_looks = 25
    batch = 40

    false_alarms = 0
    for _ in range(n_streams):
        obs = rng.binomial(1, p0, size=n_looks * batch)
        traj = sequential_trajectory(obs.tolist(), baseline=p0, alpha=alpha, batch_size=batch)
        if any(step.alarm for step in traj):
            false_alarms += 1
    assert false_alarms / n_streams <= alpha

    # Under true degradation (p = 0.22 > p0), the sequential test triggers reliably.
    detected = 0
    for _ in range(50):
        obs = rng.binomial(1, 0.22, size=n_looks * batch)
        traj = sequential_trajectory(obs.tolist(), baseline=p0, alpha=alpha, batch_size=batch)
        if any(step.alarm for step in traj):
            detected += 1
    assert detected >= 48


def test_holm_adjust_and_drift_detection():
    assert holm_adjust([0.01, 0.04, 0.20]) == pytest.approx([0.03, 0.08, 0.20])

    rng = np.random.default_rng(7)
    bank_vocab = ["card", "transfer", "balance", "pin", "deposit", "refund", "fee", "limit", "account", "statement"]
    drift_vocab = ["mortgage", "escrow", "appraisal", "underwriting", "closing", "foreclosure", "refinance", "lien"]

    def make_texts(words, n, low_len=4, high_len=8):
        out = []
        for _ in range(n):
            k = int(rng.integers(low_len, high_len + 1))
            out.append(" ".join(rng.choice(words, size=k)))
        return out

    ref_texts = make_texts(bank_vocab, 160)
    same_texts = make_texts(bank_vocab, 120)
    ref_preds = list(rng.choice(["card_lost", "refund", "top_up"], size=160, p=[0.4, 0.4, 0.2]))
    same_preds = list(rng.choice(["card_lost", "refund", "top_up"], size=120, p=[0.4, 0.4, 0.2]))
    schema = {"kind": "labels", "labels": ["card_lost", "refund", "top_up"]}

    ok_res = check_drift(ref_texts, same_texts, ref_preds=ref_preds, live_preds=same_preds, task_schema=schema,
                         alpha=0.05, n_perm=200, seed=0)
    assert not ok_res.alarm and ok_res.triggered == []

    shifted_texts = make_texts(drift_vocab, 120, low_len=12, high_len=18)
    shifted_preds = list(rng.choice(["card_lost", "refund", "top_up"], size=120, p=[0.05, 0.10, 0.85]))
    alert_res = check_drift(ref_texts, shifted_texts, ref_preds=ref_preds, live_preds=shifted_preds, task_schema=schema,
                            alpha=0.05, n_perm=400, seed=0)
    assert alert_res.alarm
    assert {"embedding", "length", "label_mix"} <= set(alert_res.triggered)


def _write_task(tmp_path: Path) -> tuple[Path, Path]:
    labels = tmp_path / "labels.txt"
    labels.write_text("card_lost\nrefund\ntop_up\n", encoding="utf-8")
    task_yaml = tmp_path / "task.yaml"
    task_yaml.write_text(
        "name: banking-mini\nkind: labels\nmetric: accuracy\ndelta: 0.05\n"
        "labels_file: labels.txt\nlabel_source: synthetic\n",
        encoding="utf-8",
    )
    return task_yaml, labels


def test_monitor_end_to_end_stationary_vs_simulated_drift(tmp_path: Path):
    task_yaml, _ = _write_task(tmp_path)
    task = TaskConfig.load(task_yaml)
    rng = np.random.default_rng(123)

    in_words = ["card", "lost", "refund", "charge", "top", "up", "balance", "wallet", "pin", "blocked"]
    drift_words = ["crypto", "staking", "airdrop", "validator", "gas", "bridge", "mnemonic", "ledger"]

    ref_rows = []
    for i in range(180):
        lab = ["card_lost", "refund", "top_up"][i % 3]
        txt = f"{lab.replace('_', ' ')} " + " ".join(rng.choice(in_words, size=5))
        ref_rows.append({"id": f"r{i}", "text": txt, "label": lab})
    ref_path = tmp_path / "ref.jsonl"
    ref_path.write_text("\n".join(json.dumps(r) for r in ref_rows) + "\n", encoding="utf-8")

    route_path = tmp_path / "route.json"
    route_path.write_text(json.dumps({
        "task_sha256": task.sha256,
        "aggregate": "min",
        "threshold": -0.5,
        "target_disagreement": 0.025,
        "calibration": {"n": 1000, "student_alone_disagreement": 0.05, "system_disagreement": 0.025},
    }), encoding="utf-8")

    # 1. Stationary shadow log: 5% disagreement, matching input mix -> OK.
    ok_shadow = []
    for i in range(120):
        lab = ["card_lost", "refund", "top_up"][i % 3]
        txt = f"{lab.replace('_', ' ')} " + " ".join(rng.choice(in_words, size=5))
        disagree = (i % 20 == 0)
        st = "top_up" if (disagree and lab != "top_up") else ("refund" if disagree else lab)
        ok_shadow.append({
            "ts": "2026-12-07T18:00:00Z",
            "request_id": f"ok-{i}",
            "route": "upstream" if disagree else "student",
            "valid": True,
            "score": -0.1,
            "text": txt,
            "student_pred": st,
            "api_pred": lab,
            "pii_scrubbed": True,
        })
    ok_shadow_path = tmp_path / "shadow_ok.jsonl"
    ok_shadow_path.write_text("\n".join(json.dumps(r) for r in ok_shadow) + "\n", encoding="utf-8")

    ok_out = tmp_path / "report_ok"
    rc = mikan_main([
        "monitor", "--task", str(task_yaml), "--shadow", str(ok_shadow_path),
        "--ref", str(ref_path), "--route", str(route_path),
        "--window", "60", "--max-windows", "4", "--out", str(ok_out), "--fail-on-alert",
    ])
    assert rc == 0
    ok_json = json.loads((ok_out / "monitor.json").read_text(encoding="utf-8"))
    assert ok_json["status"] == "OK" and not ok_json["trigger_reeval"]
    assert not (ok_out / "refresh_logs.jsonl").exists()

    # 2. Simulated drift: shifted input mix (crypto vocabulary + longer inputs + 30% kept disagreement) -> ALERT.
    bad_shadow = []
    for i in range(120):
        lab = "top_up" if i % 5 else "refund"
        txt = " ".join(rng.choice(drift_words, size=14))
        disagree = (i % 3 == 0)
        st = "card_lost" if disagree else lab
        bad_shadow.append({
            "ts": "2026-12-07T18:10:00Z",
            "request_id": f"bad-{i}",
            "route": "student",
            "valid": True,
            "score": -0.05,
            "text": txt,
            "student_pred": st,
            "api_pred": lab,
            "pii_scrubbed": True,
        })
    bad_shadow_path = tmp_path / "shadow_bad.jsonl"
    bad_shadow_path.write_text("\n".join(json.dumps(r) for r in bad_shadow) + "\n", encoding="utf-8")

    bad_out = tmp_path / "report_bad"
    rc_bad = mikan_main([
        "monitor", "--task", str(task_yaml), "--shadow", str(bad_shadow_path),
        "--ref", str(ref_path), "--route", str(route_path),
        "--window", "60", "--max-windows", "4", "--out", str(bad_out), "--fail-on-alert",
    ])
    assert rc_bad == 4
    bad_json = json.loads((bad_out / "monitor.json").read_text(encoding="utf-8"))
    assert bad_json["status"] == "ALERT" and bad_json["trigger_reeval"]
    assert "student_agreement_drop" in bad_json["reasons"]
    assert "system_agreement_drop" in bad_json["reasons"]
    assert "drift:embedding" in bad_json["reasons"]
    assert (bad_out / "monitor.md").exists()

    # Exported refresh_logs.jsonl must be directly ingestible by `mikan distil`.
    refresh_path = bad_out / "refresh_logs.jsonl"
    assert refresh_path.exists()
    calls, stats = read_logs([refresh_path])
    assert len(calls) == 120 and not stats.skipped

    # load_shadow_log validates required keys.
    loaded = load_shadow_log(bad_shadow_path)
    assert len(loaded) == 120
    with pytest.raises(ValueError, match="--baseline"):  # delta is an accuracy margin, never a default baseline
        monitor_report(loaded, task, ref_rows)


def _zipf_texts(rng, n, words=4000, shift=0):
    """Texts with many rare words, as in real traffic: every sample holds words the others lack."""
    p = 1 / np.arange(1, words + 1)
    draws = rng.choice(words, size=(n, 8), p=p / p.sum())
    return [" ".join(f"w{w + shift}" for w in d[: rng.integers(4, 9)]) for d in draws]


def test_embedding_drift_is_calibrated_with_unseen_words():
    rng = np.random.default_rng(3)
    ps = [embedding_drift(_zipf_texts(rng, 200), _zipf_texts(rng, 200), n_perm=200, seed=i)["p_value"]
          for i in range(60)]
    assert sum(p <= 0.05 for p in ps) <= 8  # 3 expected


def test_late_change_is_found_quickly():
    rng = np.random.default_rng(5)
    delays = []
    for _ in range(10):
        healthy = rng.binomial(1, 0.146, 10_000)
        worse = rng.binomial(1, 0.22, 4000)
        stream = np.concatenate([healthy, worse])
        assert not sequential_test(healthy, 0.146, alpha=0.0125).alarm
        delays.append(next(d for d in range(50, 4001, 50) if sequential_test(stream[: 10_000 + d], 0.146, 0.0125).alarm))
    assert np.median(delays) <= 1500


def test_baseline_is_an_upper_bound():
    assert 0.05 < upper_bound(50, 1000, 0.05) < 0.07
    assert upper_bound(10, 10, 0.05) == 1.0


def test_windowed_drift_budget():
    rng = np.random.default_rng(0)
    ref, live = _zipf_texts(rng, 100), _zipf_texts(rng, 130)
    res = windowed_drift(ref, live, alpha=0.05, window=50, max_windows=2)
    assert res["tested"] == 2 and res["untested_samples"] == 30 and not res["exhausted"]
    assert windowed_drift(ref, live, alpha=0.05, window=50, max_windows=1)["exhausted"]
    with pytest.raises(ValueError, match="permutations"):
        windowed_drift(ref, live, alpha=0.05, window=50, max_windows=50, n_perm=100)


def test_json_output_mix_uses_the_schema():
    schema = {"type": "object", "properties": {"kind": {"type": "string", "enum": ["a", "b"]}}, "required": ["kind"],
              "additionalProperties": False}
    a, b = '{"kind": "a"}', '{"kind": "b"}'
    r = label_mix_drift([a] * 50 + [b] * 50, [a] * 95 + [b] * 5, {"kind": "json", "schema": schema}, n_perm=400)
    assert r["n_categories"] == 2 and r["p_value"] < 0.01


def test_load_shadow_log_merges_replicas_and_skips_a_line_being_written(tmp_path: Path):
    def row(ts):
        return json.dumps({"ts": ts, "text": ts, "student_pred": "x", "api_pred": "x"})

    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    # Go drops trailing zeros of the fraction, so plain string order would be wrong here
    a.write_text(row("2026-12-07T10:00:00.5Z") + "\n" + row("2026-12-07T10:00:02Z") + "\n" + '{"ts": "2026')
    b.write_text(row("2026-12-07T10:00:00.123456789Z") + "\n")
    assert [r["ts"][17:20] for r in load_shadow_log(a, b)] == ["00.", "00.", "02Z"]
    assert load_shadow_log(a, b)[0]["ts"].endswith("789Z")
    a.write_text("{broken\n" + row("2026-12-07T10:00:02Z") + "\n")
    with pytest.raises(ValueError, match="invalid JSON"):
        load_shadow_log(a)


def test_scrub_fixtures_are_current():
    path = Path(__file__).parents[1] / scrub_fixtures.PATH
    assert json.loads(path.read_text(encoding="utf-8")) == scrub_fixtures.build()


def test_exit_whole_monitor_over_repeated_looks(tmp_path: Path):
    """Phase 8 exit: the whole report, looked at repeatedly, rarely alarms when healthy and finds a mid-log drift."""
    task = TaskConfig.load(_write_task(tmp_path)[0])
    rng = np.random.default_rng(11)
    labels = np.array(["card_lost", "refund", "top_up"])

    def rows(n, p_bad, mix, shift=0):
        out = []
        for text, y in zip(_zipf_texts(rng, n, words=400, shift=shift), rng.choice(3, n, p=mix)):
            wrong = rng.random() < p_bad
            out.append({"text": text, "api_pred": labels[y], "student_pred": labels[(y + wrong) % 3],
                        "route": "upstream" if rng.random() < 0.5 else "student"})
        return out

    def first_alarm(stream, ref, looks):
        ref_rows = [{"id": str(i), "text": r["text"]} for i, r in enumerate(ref)]
        preds = [{"id": str(i), "pred": r["api_pred"]} for i, r in enumerate(ref)]
        for n in looks:
            res = monitor_report(stream[:n], task, ref_rows, ref_preds=preds, baseline=0.1, system_baseline=0.05,
                                 window=50, max_windows=4)
            if res["trigger_reeval"]:
                return n, res["reasons"]
        return None, []

    even, skewed = [1 / 3] * 3, [0.05, 0.15, 0.8]
    healthy = [first_alarm(rows(200, 0.1, even), rows(150, 0, even), (50, 100, 150, 200))[0] for _ in range(40)]
    assert sum(n is not None for n in healthy) <= 5  # at most 2 expected

    for _ in range(5):  # the input mix shifts halfway through the log
        ref = rows(150, 0, even)
        n, reasons = first_alarm(rows(100, 0.1, even) + rows(100, 0.1, skewed, shift=300), ref, (150, 200))
        assert n is not None and {"drift:embedding", "drift:label_mix"} & set(reasons)
