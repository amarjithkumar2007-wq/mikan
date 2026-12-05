import json

import numpy as np
import pytest

from mikan import frames as fr
from mikan import jsontask as jt
from mikan.eval.data import INVALID, WRONG, align_for_task, align_json
from mikan.eval.report import evaluate, render_markdown
from mikan.intake.runs import write_run
from mikan.tasks import TaskConfig

SCHEMA = {
    "type": "object",
    "properties": {
        "entities": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "type": {"type": "string", "enum": ["person", "location", "organization"]},
                    "text": {"type": "string", "minLength": 1},
                },
                "required": ["type", "text"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["entities"],
    "additionalProperties": False,
}

GOLD = {"entities": [{"type": "person", "text": "Alice Smith"}, {"type": "location", "text": "New York"}]}


def j(obj) -> str:
    return json.dumps(obj)


def test_validate_schema():
    assert jt.validate_schema(SCHEMA) == SCHEMA
    with pytest.raises(ValueError, match="unsupported JSON Schema keyword"):
        jt.validate_schema({"type": "object", "patternProperties": {}})
    with pytest.raises(ValueError, match="unsupported schema type"):
        jt.validate_schema({"type": "tuple"})
    with pytest.raises(ValueError, match="minLength"):
        jt.validate_schema({"type": "string", "minLength": True})


@pytest.mark.parametrize("raw", [
    None, "", "Alice", "```json\n{}\n```", j([GOLD]),
    j({}),
    j({**GOLD, "extra": 1}),
    j({"entities": [{"type": "Person", "text": "Alice"}]}),  # enum is case-sensitive
    j({"entities": [{"type": "person", "text": ""}]}),  # minLength: 1
    j({"entities": [{"type": "person", "text": "Alice", "extra": 1}]}),
    j({"entities": "none"}),
    '{"entities": NaN}',
    j(GOLD) + " trailing",
])
def test_parse_rejects_invalid(raw):
    assert jt.parse(raw, SCHEMA) is None


def test_parse_bool_vs_int_and_number():
    s = {
        "type": "object",
        "properties": {
            "count": {"type": "integer"},
            "score": {"type": "number"},
            "flag": {"type": "boolean"},
            "tag": {"enum": [1, "ok"]},
        },
        "required": ["count", "score", "flag", "tag"],
        "additionalProperties": False,
    }
    assert jt.parse(j({"count": 2, "score": 1, "flag": False, "tag": 1}), s) is not None
    assert jt.parse(j({"count": True, "score": 1.5, "flag": False, "tag": 1}), s) is None
    assert jt.parse(j({"count": 2, "score": True, "flag": False, "tag": 1}), s) is None
    assert jt.parse(j({"count": 2.0, "score": 1.5, "flag": False, "tag": 1}), s) is None
    assert jt.parse(j({"count": 2, "score": 1.5, "flag": False, "tag": True}), s) is None


def test_exact_match_multiset_and_string_rules():
    pred = {"entities": [{"type": "location", "text": "new  york"}, {"type": "person", "text": "alice smith"}]}
    assert jt.exact_match(jt.parse(j(pred), SCHEMA), GOLD, SCHEMA)
    assert jt.canonical(pred, SCHEMA) == jt.canonical(GOLD, SCHEMA)
    # repeated identical entities form a multiset, not a set
    rep = {"entities": GOLD["entities"] + GOLD["entities"][:1]}
    assert not jt.exact_match(rep, GOLD, SCHEMA)
    # enum differences do not match even if case differs
    wrong_type = {"entities": [{"type": "person", "text": "New York"}]}
    assert not jt.exact_match(wrong_type, {"entities": [{"type": "location", "text": "New York"}]}, SCHEMA)


def test_field_f1_and_grounding():
    half = {"entities": [{"type": "person", "text": "alice smith"}, {"type": "location", "text": "London"}]}
    assert jt.field_f1(half, GOLD, SCHEMA) == pytest.approx(0.5)
    # swapped type + text does not match either unit
    swapped = {"entities": [{"type": "location", "text": "Alice Smith"}, {"type": "person", "text": "New York"}]}
    assert jt.field_f1(swapped, GOLD, SCHEMA) == 0.0
    assert jt.field_f1({"entities": []}, {"entities": []}, SCHEMA) == 1.0
    assert jt.field_f1(None, {"entities": []}, SCHEMA) == 0.0

    text = "Alice Smith visited New York"
    assert jt.grounded(GOLD, text, SCHEMA) == 1.0
    assert jt.grounded(half, text, SCHEMA) == 0.5
    # enum strings do not need to appear in text
    assert jt.grounded({"entities": [{"type": "organization", "text": "Alice Smith"}]}, text, SCHEMA) == 1.0
    assert jt.grounded({"entities": []}, text, SCHEMA) == 1.0


def test_frames_as_special_case_of_json():
    fschema = fr.json_schema(["alarm_set", "weather_query"], ["time", "date"])
    f1 = {"intent": "alarm_set", "slots": [{"type": "time", "value": "nine am"}, {"type": "date", "value": "friday"}]}
    f2 = {"intent": "alarm_set", "slots": [{"type": "date", "value": "Friday"}, {"type": "time", "value": "nine  am"}]}
    assert jt.exact_match(f1, f2, fschema)
    assert jt.grounded(f1, "wake me at nine am on friday", fschema) == 1.0


def test_reward():
    text = "Alice Smith visited New York"
    assert jt.reward("not json", GOLD, text, SCHEMA) == 0.0
    assert jt.reward(j(GOLD), GOLD, text, SCHEMA) == pytest.approx(1.0)
    # ungrounded span earns only the validity floor (0.1) when field_f1 is 0
    invented = {"entities": [{"type": "person", "text": "Bob"}]}
    assert jt.reward(j(invented), GOLD, text, SCHEMA) == pytest.approx(0.1)
    # half right (1/2 f1), one invented (1/2 grounded) -> 0.1 + 0.9 * (2/4) * 0.5
    mixed = {"entities": [{"type": "person", "text": "Alice Smith"}, {"type": "location", "text": "Mars"}]}
    assert jt.reward(j(mixed), GOLD, text, SCHEMA) == pytest.approx(0.1 + 0.9 * 0.5 * 0.5)


def _gold_rows():
    return [
        {"id": "a", "text": "Alice Smith visited New York", "json": GOLD},
        {"id": "b", "text": "Acme Corp opened", "json": {"entities": [{"type": "organization", "text": "Acme Corp"}]}},
        {"id": "c", "text": "Nothing happened", "json": {"entities": []}},
    ]


def test_align_json_and_report(tmp_path):
    gold = _gold_rows()
    preds = {"s": [
        {"id": "a", "pred": j(GOLD)},
        {"id": "b", "pred": j({"entities": []})},
        {"id": "c", "pred": "not json"},
    ]}
    al = align_json(gold, preds, SCHEMA)
    assert al.preds["s"].tolist() == [0, WRONG, INVALID]
    s = al.json_summary["s"]
    assert s["exact_match"] == pytest.approx(1 / 3)
    assert s["validity_rate"] == pytest.approx(2 / 3)
    assert s["field_f1"] == pytest.approx(2 * 2 / (2 + 3))

    (tmp_path / "schema.json").write_text(json.dumps(SCHEMA))
    cfg = tmp_path / "t.yaml"
    cfg.write_text("name: t\nkind: json\nmetric: accuracy\ndelta: 0.03\nn_boot: 200\nschema_file: schema.json\n")
    task = TaskConfig.load(cfg)
    assert task.kind == "json" and task.schema_file == (tmp_path / "schema.json").resolve()

    gold_many = [{**r, "id": f"{r['id']}{i}"} for i, r in enumerate(gold * 20)]
    perfect = [{"id": r["id"], "pred": jt.to_json(r["json"])} for r in gold_many]
    al2 = align_for_task(task, gold_many, {"teacher": perfect, "student": perfect})
    rep = evaluate(al2, task)
    assert rep["kind"] == "json" and rep["decision"] == "PASS" and rep["slices"] == []
    md = render_markdown(rep)
    assert "Exact match" in md and "Field F1" in md and "Per-label slices" not in md

    acc = write_run(tmp_path / "run", "val", gold, [p["pred"] for p in preds["s"]], {}, schema=SCHEMA)
    assert acc == pytest.approx(1 / 3)


def test_json_config_validation(tmp_path):
    cfg = tmp_path / "t.yaml"
    cfg.write_text("name: t\nkind: json\nmetric: macro_f1\ndelta: 0.03\nschema_file: s.json\n")
    with pytest.raises(ValueError, match="exact JSON match"):
        TaskConfig.load(cfg)
    cfg.write_text("name: t\nkind: json\nmetric: accuracy\ndelta: 0.03\n")
    with pytest.raises(ValueError, match="schema_file"):
        TaskConfig.load(cfg)


@pytest.mark.parametrize("schema", [None, {"type": "object", "properties": {"n": {"type": ["number", "null"]}}},
                                    {"type": "object", "properties": {"n": {"type": "number"}}}])
def test_integral_floats_equal_ints_under_any_schema(schema):
    assert jt.exact_match({"n": 1.0}, {"n": 1}, schema)
    assert jt.field_f1({"n": 2.0}, {"n": 2}, schema) == 1.0
    assert not jt.exact_match({"n": 1.5}, {"n": 1}, schema)
