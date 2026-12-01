import json
import math
from pathlib import Path

import pytest

from mikan.prompts import prompt_sha256
from mikan.serve import plan

CFG = plan.load_config()
HAVE_DATA = all((plan.REPO / t[k] / f).exists() for t in CFG["tasks"].values()
                for k, f in (("data", "train.jsonl"), ("teacher_run", "train_preds.jsonl")))
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="prepared data and teacher runs are local only")


def test_config_names_known_variants_and_pinned_adapters():
    assert CFG["evaluation"]["decision_variant"] in plan.VARIANTS
    assert set(CFG["evaluation"]["variants"]) | {CFG["gguf"]["variant"]} == set(plan.VARIANTS)
    for s in CFG["students"].values():
        assert s["task"] in CFG["tasks"] and len(s["revision"]) == 40


def test_bench_passes_are_disjoint_and_fit_val():
    for smoke in (False, True):
        passes = plan.bench_passes(CFG, smoke)
        assert [p["name"] for p in passes] == ["warmup", "latency", "throughput"]
        for a, b in zip(passes, passes[1:]):
            assert b["start"] == a["start"] + a["n"]
    full = plan.bench_passes(CFG)
    assert full[-1]["start"] + full[-1]["n"] <= 1000  # Banking77 val has 1,000 items


def test_percentile_and_summary():
    assert plan.percentile([3.0, 1.0, 2.0], 50) == 2.0
    assert plan.percentile([0.0, 10.0], 95) == pytest.approx(9.5)
    assert math.isnan(plan.percentile([], 50))
    recs = [{"latency": 0.1 * (i + 1), "completion_tokens": 5, "prompt_tokens": 40} for i in range(10)]
    s = plan.summarize(recs, wall=2.0, rates={"gpu": 0.8, "container": 1.2})
    assert s["requests_per_second"] == 5.0 and s["output_tokens_per_second"] == 25.0
    assert s["latency_p50_ms"] == pytest.approx(550.0)
    assert s["usd_per_1k_calls_gpu"] == pytest.approx(0.8 / 3600 * 2.0 / 10 * 1000)


def test_container_rate_adds_cpu_and_memory():
    r = plan.usd_per_hour(CFG, "L4")
    assert r["gpu"] == 0.80 and r["container"] == pytest.approx(0.80 + 4 * 0.0473 + 16 * 0.008)


def test_golden_once_after_val(tmp_path):
    plan.check_eval_allowed("x", "w4a16", "val", tmp_path)
    with pytest.raises(ValueError, match="val before golden"):
        plan.check_eval_allowed("x", "w4a16", "golden", tmp_path)
    d = plan.run_dir("x", "w4a16", tmp_path)
    d.mkdir(parents=True)
    (d / "val_preds.jsonl").write_text("")
    plan.check_eval_allowed("x", "w4a16", "golden", tmp_path)
    (d / "golden_preds.jsonl").write_text("")
    with pytest.raises(ValueError, match="one look"):
        plan.check_eval_allowed("x", "w4a16", "golden", tmp_path)
    with pytest.raises(ValueError, match="val-only"):
        plan.check_eval_allowed("x", "w4a16-free", "golden", tmp_path)
    with pytest.raises(ValueError):
        plan.check_eval_allowed("x", "fp8", "val", tmp_path)


@needs_data
def test_calibration_is_train_only_with_teacher_targets():
    for task in ("banking77", "massive"):
        pairs = plan.calibration_pairs(CFG, task)
        assert len(pairs) == CFG["quantization"]["calibration"]["n"]
        data = plan.REPO / CFG["tasks"][task]["data"]
        held_out = {json.loads(x)["text"] for f in ("val.jsonl", "golden.jsonl")
                    for x in (data / f).read_text().splitlines() if x.strip()}
        assert not {t for t, _ in pairs} & held_out
        assert pairs == plan.calibration_pairs(CFG, task)  # seeded
    frame = json.loads(plan.calibration_pairs(CFG, "massive")[0][1])
    assert set(frame) == {"intent", "slots"}


@needs_data
def test_teacher_prompt_matches_the_labelling_run():
    req = plan.teacher_request(CFG, "banking77", "val")
    run = json.loads((plan.REPO / CFG["tasks"]["banking77"]["teacher_run"] / "val_meta.json").read_text())
    assert prompt_sha256(req["system"]) == run["prompt_sha256"]
    assert len(req["constraint"]["choice"]) == 77
    m = plan.teacher_request(CFG, "massive", "smoke")
    assert isinstance(m["system"], list) and len(m["system"]) == 50 and "json" in m["constraint"]
    s = plan.student_request(CFG, "massive-qwen3-0.6b-grpo", "smoke")
    assert s["max_tokens"] == 96 and isinstance(s["system"], str)


def test_gguf_prompt_and_label_grammar():
    from mikan.serve.gguf import labels_gbnf, render

    assert render("S", "hi") == ("<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n"
                                 "<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert labels_gbnf(["a_b", 'say "x"', "back\\slash"]) == 'root ::= "a_b" | "say \\"x\\"" | "back\\\\slash"\n'
    plan.check_eval_allowed("x", "q4_k_m", "val", Path("/nonexistent"))


def _space_module():
    import importlib.util

    spec = importlib.util.spec_from_file_location("mikan_demo", plan.REPO / "spaces" / "demo" / "mikan_demo.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_space_matches_the_evaluated_prompt_grammar_and_schema():
    from mikan.frames import json_schema
    from mikan.serve import gguf
    from mikan.train.examples import STUDENT_FRAMES_SYSTEM, STUDENT_SYSTEM

    d = _space_module()
    assert d.BANKING_SYSTEM == STUDENT_SYSTEM and d.FRAMES_SYSTEM == STUDENT_FRAMES_SYSTEM
    for s, t in [("sys", "wake me at 9"), (STUDENT_SYSTEM, 'a "quoted" text')]:
        assert d.render(s, t) == gguf.render(s, t)
    assert d.labels_gbnf(["a", 'b"c']) == gguf.labels_gbnf(["a", 'b"c'])
    assert d.frame_schema(["i1", "i2"], ["t1"]) == json_schema(["i1", "i2"], ["t1"])


def test_space_highlight():
    d = _space_module()
    text = "Wake me at nine am on friday"
    out = d.highlight(text, [{"type": "time", "value": "nine am"}, {"type": "date", "value": "friday"},
                             {"type": "x", "value": "not there"}])
    assert "".join(s for s, _ in out) == text
    assert [(s, t) for s, t in out if t] == [("nine am", "time"), ("friday", "date")]
    assert d.parse_frame('{"intent": "a", "slots": []}') == {"intent": "a", "slots": []}
    assert d.parse_frame("nope") is None


def test_space_build_splits_the_prompt_around_the_input():
    import importlib.util

    spec = importlib.util.spec_from_file_location("space_build", plan.REPO / "spaces" / "demo" / "build.py")
    build = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build)
    from mikan.serve import gguf

    for system in (build.d.FRAMES_SYSTEM, build.d.BANKING_SYSTEM):
        pre, post = build.around(system)
        assert pre + "turn on the lights" + post == gguf.render(system, "turn on the lights")
