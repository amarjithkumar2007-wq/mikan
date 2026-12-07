import json
import math
import random
from pathlib import Path

import pytest

from mikan.route import fixtures
from mikan.route.calibrate import calibrate, cost, same_answer, system_predictions, write_route
from mikan.route.rule import aggregate, answer, bypass_reason, decide, student_input
from mikan.route.score import calibration_rows, cut
from mikan.train.gen import postprocess

REPO = Path(__file__).resolve().parents[1]
LABELS = {"kind": "labels", "labels": ["a", "b", "c"]}


def test_committed_fixtures_match_the_rule(tmp_path):
    fixtures.write(tmp_path)
    fresh = {p.name: p.read_text() for p in tmp_path.glob("*.json")}
    committed = {p.name: p.read_text() for p in (REPO / "router" / "testdata").glob("*.json")}
    assert fresh == committed, "router/testdata is stale: run `uv run python -m mikan.route.fixtures`"
    assert len(committed) >= 30


@pytest.mark.parametrize("text", ["refund", " refund\n", "refund\ntop_up", "\n\nrefund  \nx", "\x1frefund", ""])
def test_answer_is_evaluation_postprocessing(text):
    assert answer(text, LABELS) == postprocess(text, first_line=True)
    assert answer(text, {"kind": "frames", "intents": [], "slot_types": []}) == postprocess(text, first_line=False)
    assert answer(text, {"kind": "json", "schema": {"type": "object"}}) == postprocess(text, first_line=False)


def test_aggregates_and_decide():
    assert aggregate([-0.1, -0.5], "min") == -0.5
    assert aggregate([-0.1, -0.5], "mean") == pytest.approx(-0.3)
    assert aggregate([], "sum") == -math.inf
    assert decide("a", [-0.2], LABELS, -0.2, "min")["route"] == "student"  # ties go to the student
    assert decide("a", [-0.21], LABELS, -0.2, "min")["route"] == "upstream"
    assert decide("z", [0.0], LABELS, -1, "min") == {"route": "upstream", "answer": "z", "valid": False, "score": 0.0}
    with pytest.raises(ValueError):
        aggregate([1.0], "max")


def test_requests():
    r = {"messages": [{"role": "user", "content": "Q:\nhello\n-"}]}
    assert bypass_reason(r) is None and student_input(r, "Q:\n", "\n-") == "hello"
    assert bypass_reason({**r, "tools": [{}]}) == "tools"
    assert bypass_reason({"messages": []}) == "no_messages"


def synthetic(n=2000, seed=0):
    """Student answers whose confidence tracks agreement with the teacher."""
    rng = random.Random(seed)
    scored, teacher, gold = [], [], []
    for i in range(n):
        t = rng.choice("abc")
        conf = rng.random()
        agree = rng.random() < 0.6 + 0.4 * conf
        s = t if agree else rng.choice([x for x in "abc" if x != t])
        scored.append({"id": str(i), "pred": s, "token_logprobs": [math.log(0.05 + 0.95 * conf), -0.01]})
        teacher.append({"id": str(i), "pred": t})
        gold.append({"id": str(i), "label": t if rng.random() < 0.85 else rng.choice("abc"), "text": f"x{i}"})
    return scored, teacher, gold


def test_calibration_meets_target_with_fewest_escalations():
    scored, teacher, _ = synthetic()
    route = calibrate(scored, teacher, LABELS, target=0.02)
    c = route["calibration"]
    assert c["system_disagreement"] <= 0.02 < c["student_alone_disagreement"]
    assert 0 < c["escalated_share"] < 1
    # the next lower threshold (one more item kept) would break the target
    looser = [x for x in route["per_aggregate"][route["aggregate"]]["curve"] if x["threshold"] < route["threshold"]]
    assert not looser or looser[0]["disagreement"] > 0.02 or looser[0]["kept_share"] == c["kept_share"]
    preds, counts = system_predictions(scored, teacher, LABELS, route)
    differs = sum(p["pred"] != t["pred"] for p, t in zip(preds, teacher))
    assert differs / len(preds) == pytest.approx(c["system_disagreement"])
    assert counts["escalated_share"] == pytest.approx(c["escalated_share"])


def test_calibration_edge_cases(tmp_path):
    scored, teacher, _ = synthetic(200)
    with pytest.raises(ValueError, match="no teacher answer"):
        calibrate(scored, teacher[:-1], LABELS, 0.02)
    bad = [{**r, "pred": "z"} for r in scored]
    with pytest.raises(ValueError, match="cannot be routed"):
        calibrate(bad, teacher, LABELS, 0.0)
    route = calibrate(scored, teacher, LABELS, 0.05)
    write_route(route, tmp_path / "route.json", {"task_sha256": "x"})
    with pytest.raises(ValueError, match="frozen"):
        write_route(route, tmp_path / "route.json", {})
    assert cost(0.2, 0.002, 0.01) == {"student_per_1k": 0.002, "api_per_1k": 0.01, "system_per_1k": 0.004,
                                      "system_vs_api": pytest.approx(0.4)}
    assert same_answer('{"intent": "x", "slots": []}', ' {"slots": [], "intent": "x"}',
                       {"kind": "frames", "intents": ["x"], "slot_types": []})
    jschema = {
        "type": "object",
        "properties": {"items": {"type": "array", "items": {"type": "string"}}},
        "required": ["items"],
        "additionalProperties": False,
    }
    assert same_answer('{"items": ["Alpha", "Beta"]}', '{"items": ["beta", "alpha"]}',
                       {"kind": "json", "schema": jschema})
    assert not same_answer('{"items": ["Alpha"]}', '{"extra": 1}', {"kind": "json", "schema": jschema})


def test_cli_calibrate_and_report(tmp_path, capsys):
    from mikan.distil.cli import main

    (tmp_path / "labels.txt").write_text("a\nb\nc\n")
    (tmp_path / "task.yaml").write_text("name: t\nmetric: accuracy\ndelta: 0.03\nn_boot: 500\nlabels_file: labels.txt\n")
    cal_s, cal_t, _ = synthetic(2000, seed=1)
    gold_s, gold_t, gold = synthetic(1500, seed=2)
    for name, rows in [("cal_s", cal_s), ("cal_t", cal_t), ("gold_s", gold_s), ("gold_t", gold_t), ("gold", gold)]:
        (tmp_path / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    p = str(tmp_path)
    assert main(["route", "calibrate", "--task", f"{p}/task.yaml", "--scored", f"{p}/cal_s.jsonl", "--teacher",
                 f"{p}/cal_t.jsonl", "--out", f"{p}/route.json"]) == 0
    assert main(["route", "report", "--task", f"{p}/task.yaml", "--gold", f"{p}/gold.jsonl", "--teacher",
                 f"{p}/gold_t.jsonl", "--scored", f"{p}/gold_s.jsonl", "--route", f"{p}/route.json",
                 "--student-cost", "0.002", "--api-cost", "0.01", "--out", f"{p}/rep"]) == 0
    out = capsys.readouterr().out
    assert "system: PASS" in out and "student: FAIL" in out
    summary = json.loads((tmp_path / "rep" / "routing.json").read_text())
    assert summary["system"]["decision"] == "PASS" and summary["cost_per_1k_calls"]["system_vs_api"] < 1
    assert "student + fallback" in (tmp_path / "rep" / "routing.md").read_text()
    # a route file calibrated for another task version is refused
    (tmp_path / "task.yaml").write_text((tmp_path / "task.yaml").read_text() + "seed: 1\n")
    assert main(["route", "report", "--task", f"{p}/task.yaml", "--gold", f"{p}/gold.jsonl", "--teacher",
                 f"{p}/gold_t.jsonl", "--scored", f"{p}/gold_s.jsonl", "--route", f"{p}/route.json",
                 "--out", f"{p}/rep2"]) == 2
    (tmp_path / "task.yaml").write_text((tmp_path / "task.yaml").read_text().replace("seed: 1\n", ""))
    cfg_args = ["route", "config", "--task", f"{p}/task.yaml", "--route", f"{p}/route.json", "--student-url",
                "http://s:8000/v1", "--student-model", "m", "--upstream-url", "https://api.example.com/v1",
                "--out", f"{p}/router.json"]
    assert main(cfg_args) == 0 and main(cfg_args) == 2  # no silent overwrite
    cfg = json.loads((tmp_path / "router.json").read_text())
    route = json.loads((tmp_path / "route.json").read_text())
    assert cfg["route"] == {"aggregate": route["aggregate"], "threshold": route["threshold"]}
    assert cfg["task"] == {"kind": "labels", "labels": ["a", "b", "c"]}
    assert cfg["student"]["structured_outputs"] == {"choice": ["a", "b", "c"]} and cfg["student"]["system"]


def test_score_helpers():
    rows = [{"id": str(i)} for i in range(10)]
    cal = calibration_rows(rows, 6)
    from mikan.train.examples import nested_subset

    assert {r["id"] for r in cal} == {r["id"] for r in rows} - {r["id"] for r in nested_subset(rows, 6)}
    assert cut([5, 6, 99, 7], [-0.1, -0.2, -0.3, -0.4], {99}) == [-0.1, -0.2]
    with pytest.raises(ValueError):
        calibration_rows(rows, 10)


def test_cli_config_for_json_task(tmp_path):
    from mikan.distil.cli import main

    schema = {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"], "additionalProperties": False}
    (tmp_path / "schema.json").write_text(json.dumps(schema))
    (tmp_path / "task.yaml").write_text("name: j\nkind: json\nmetric: accuracy\ndelta: 0.03\nschema_file: schema.json\n")
    from mikan.tasks import TaskConfig
    task = TaskConfig.load(tmp_path / "task.yaml")
    (tmp_path / "route.json").write_text(json.dumps({
        "aggregate": "min", "threshold": -0.1, "task_sha256": task.sha256,
    }))
    assert main([
        "route", "config", "--task", str(tmp_path / "task.yaml"), "--route", str(tmp_path / "route.json"),
        "--student-url", "http://s:8000/v1", "--student-model", "m", "--upstream-url", "https://api.example.com/v1",
        "--shadow-rate", "0.1", "--shadow-log", str(tmp_path / "shadow.jsonl"),
        "--out", str(tmp_path / "router.json"),
    ]) == 0
    cfg = json.loads((tmp_path / "router.json").read_text())
    assert cfg["task"] == {"kind": "json", "schema": schema}
    assert cfg["student"]["structured_outputs"] == {"json": schema}
    assert cfg["shadow"] == {"rate": 0.1, "log_path": str(tmp_path / "shadow.jsonl")}
