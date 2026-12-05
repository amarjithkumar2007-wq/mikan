import json
import random

import pytest

from mikan.distil import golden as gd
from mikan.distil.cli import main
from mikan.distil.infer import draft_yaml, infer
from mikan.distil.workspace import DONE, WAIT, Options, Workspace

LABELS = ["card_lost", "refund", "top_up"]
INTENTS = ["alarm_set", "play_music"]
BANK_SYS = "You classify bank messages into one intent.\n\nIntents:\n" + "\n".join(f"- {x}" for x in LABELS)
FRAME_SYS = "You parse requests into frames.\n\nIntents: alarm_set, play_music"


def chat(system, text, out):
    return {"request": {"model": "api-model", "messages": [{"role": "system", "content": system},
                                                           {"role": "user", "content": text}]},
            "response": {"choices": [{"message": {"content": out}, "finish_reason": "stop"}]}}


def frame(intent, slots=()):
    return {"intent": intent, "slots": [{"type": t, "value": v} for t, v in slots]}


def make_logs(tmp_path, n=400, api_error=0.1, seed=0):
    """A mixed log file (a labels task and a frames task) and reference answers for both."""
    rng = random.Random(seed)
    lines, ref_bank, ref_frames = [], [], []
    for i in range(n):
        gold = LABELS[i % 3]
        out = rng.choice(LABELS) if rng.random() < api_error else gold
        text = f"message {i} about {gold.replace('_', ' ')}"
        lines.append(chat(BANK_SYS, text, out))
        ref_bank.append({"text": text, "label": gold})
    for i in range(n):
        f = frame("alarm_set", [("time", f"{i % 12 + 1} am")]) if i % 2 else frame("play_music", [("song_name", f"song {i}")])
        text = f"request {i}: " + ("wake me at " if i % 2 else "play ") + f["slots"][0]["value"]
        out = frame("play_music") if rng.random() < api_error else f
        lines.append(chat(FRAME_SYS, text, json.dumps(out)))
        ref_frames.append({"text": text, "frame": f})
    lines.append(lines[0])  # a duplicate
    rng.shuffle(lines)
    logs = tmp_path / "logs.jsonl"
    logs.write_text("".join(json.dumps(x) + "\n" for x in lines))
    for name, rows in (("ref_bank.jsonl", ref_bank), ("ref_frames.jsonl", ref_frames)):
        (tmp_path / name).write_text("".join(json.dumps(x) + "\n" for x in rows))
    return logs


def test_infer_kinds():
    assert infer(["a", "b", "a", "a"])["kind"] == "labels"
    fr_out = infer([json.dumps(frame("alarm_set", [("time", "9")]))] * 9 + ["junk"])
    assert fr_out["kind"] == "frames" and fr_out["intents"] == {"alarm_set": 9} and fr_out["invalid"] == 1
    assert infer([f"free text answer number {i}" for i in range(50)])["kind"] == "unsupported"
    js_out = infer([json.dumps({"name": f"x{i}", "kind": ["a", "b"][i % 2]}) for i in range(20)])
    assert js_out["kind"] == "json" and js_out["valid"] == 20
    assert js_out["schema"]["properties"]["name"] == {"type": "string", "minLength": 1}
    assert js_out["schema"]["properties"]["kind"] == {"type": "string", "enum": ["a", "b"]}
    assert infer([json.dumps({"x": f"s{i}" if i % 2 else i}) for i in range(20)])["kind"] == "unsupported"
    assert "delta: null" in draft_yaml("t", infer(["a", "b", "a", "b"]), 4, "src", None)
    assert "schema_file: ../data/t/schema.json" in draft_yaml("t", js_out, 20, "src", None)


def test_default_assumed_disagreement_depends_on_kind():
    from mikan.distil.workspace import ASSUMED_DISAGREEMENT

    assert ASSUMED_DISAGREEMENT == {"labels": 0.15, "frames": 0.25, "json": 0.25}
    # the frames default sizes a larger golden set than the labels default at the same margin
    assert gd.sample_size(0.25, 0.03, 0, 0.8, 0.95, 10**6, 1)["n"] > gd.sample_size(0.15, 0.03, 0, 0.8, 0.95, 10**6, 1)["n"]


def test_stratified_sample_is_proportional_and_seeded():
    recs = [{"id": f"{i:03d}", "label": "big" if i < 90 else "small"} for i in range(100)]
    s = gd.stratified_sample(recs, 20, lambda r: r["label"], seed=1)
    assert len(s) == 20 and sum(r["label"] == "small" for r in s) == 2
    assert s == gd.stratified_sample(recs, 20, lambda r: r["label"], seed=1)


def test_interactive_review_accept_fix_skip_and_resume(tmp_path):
    schema = {"labels": {"a", "b"}}
    cands = [{"id": "1", "text": "x", "output": "a"}, {"id": "2", "text": "y", "output": "zzz"},
             {"id": "3", "text": "z", "output": "b"}, {"id": "4", "text": "w", "output": "b"}]
    answers = iter(["", "", "nope", "b", "s", "q"])  # accept; can't accept invalid; bad fix; fix; skip; quit
    path = tmp_path / "review.jsonl"
    counts = gd.review(cands, path, "labels", schema, read=lambda _: next(answers))
    assert counts == {"candidates": 4, "accepted": 1, "fixed": 1, "skipped": 1, "pending": 1}
    counts = gd.review(cands, path, "labels", schema, read=lambda _: "")  # resumes at item 4
    assert counts["pending"] == 0 and counts["accepted"] == 2
    assert [d["gold"] for d in gd.read_jsonl(path) if d["decision"] == "fixed"] == ["b"]


def run(ws, opts, logs=None):
    out = []
    code = ws.run(opts, log=out.append)
    return code, "\n".join(out)


@pytest.mark.parametrize("group,ref,kind", [("g1", "ref_bank.jsonl", "labels"), ("g2", "ref_frames.jsonl", "frames")])
def test_distil_end_to_end(tmp_path, group, ref, kind):
    logs = make_logs(tmp_path)
    ws = Workspace("t", tmp_path)
    opts = Options(logs=[logs], requests=[], reference=tmp_path / ref)

    code, out = run(ws, opts)  # two tasks in the logs: must choose
    assert code == WAIT and "--group" in out and not ws.records.exists()

    opts.group = group
    code, out = run(ws, opts)  # stops for delta
    assert code == WAIT and "set delta" in out and ws.kind() == kind
    ws.task_yaml.write_text(ws.task_yaml.read_text().replace("delta: null", "delta: 0.05"))

    code, out = run(ws, opts)  # freezes, samples, reviews, builds, waits for training
    assert code == WAIT and "kaggle_job push" in out, out
    cfg = json.loads(ws.kaggle_configs.read_text())[0]
    assert cfg["task"] == "t" and cfg["teacher_dir"] == "t-api"

    golden = gd.read_jsonl(ws.task_dir / "golden.jsonl")
    train = gd.read_jsonl(ws.task_dir / "train.jsonl")
    val = gd.read_jsonl(ws.task_dir / "val.jsonl")
    assert golden and train and val
    gold_ids = {r["id"] for r in golden}
    assert not gold_ids & {r["id"] for r in train + val}
    reviews = gd.read_jsonl(ws.review)
    assert {d["decision"] for d in reviews} == {"accepted", "fixed"}  # the API was wrong on some items
    for split in ("train", "val", "golden"):
        assert len(gd.read_jsonl(ws.api_dir / f"{split}_preds.jsonl")) == len(gd.read_jsonl(ws.task_dir / f"{split}.jsonl"))

    # a student that copies the API passes; the report compares api with student on the reviewed golden set
    student = tmp_path / "student_golden.jsonl"
    student.write_text((ws.api_dir / "golden_preds.jsonl").read_text())
    opts.student_preds = student
    code, out = run(ws, opts)
    assert code == DONE and "report: PASS" in out, out
    report = json.loads((tmp_path / "reports" / "t" / tmp_path.name / "report.json").read_text())
    assert report["decision"] == "PASS"

    # the task is frozen: editing it afterwards is refused
    labels_file = ws.task_dir / ("intents.txt" if kind == "frames" else "labels.txt")
    labels_file.write_text(labels_file.read_text() + "extra\n")
    with pytest.raises(ValueError, match="changed after the task was frozen"):
        ws.freeze()


def test_distil_json_end_to_end(tmp_path):
    rng = random.Random(0)
    lines, refs = [], []
    sys_prompt = "Extract entities as JSON."
    for i in range(400):
        kind = "person" if i % 2 else "location"
        ent = {"type": kind, "text": f"Name{i}"}
        gold = {"entities": [ent]}
        text = f"Sentence {i} mentions Name{i}"
        out = {"entities": []} if rng.random() < 0.1 else gold
        lines.append(chat(sys_prompt, text, json.dumps(out)))
        refs.append({"text": text, "json": gold})
    logs = tmp_path / "json_logs.jsonl"
    ref_path = tmp_path / "ref_json.jsonl"
    logs.write_text("".join(json.dumps(x) + "\n" for x in lines))
    ref_path.write_text("".join(json.dumps(x) + "\n" for x in refs))

    ws = Workspace("j", tmp_path)
    opts = Options(logs=[logs], requests=[], reference=ref_path)
    code, out = run(ws, opts)
    assert code == WAIT and "set delta" in out and ws.kind() == "json"
    ws.task_yaml.write_text(ws.task_yaml.read_text().replace("delta: null", "delta: 0.05"))
    code, out = run(ws, opts)
    assert code == WAIT and "kaggle_job push" in out, out

    student = tmp_path / "student_golden.jsonl"
    student.write_text((ws.api_dir / "golden_preds.jsonl").read_text())
    opts.student_preds = student
    code, out = run(ws, opts)
    assert code == DONE and "report: PASS" in out, out
    report = json.loads((tmp_path / "reports" / "j" / tmp_path.name / "report.json").read_text())
    assert report["kind"] == "json" and report["decision"] == "PASS"

    (ws.task_dir / "schema.json").write_text("{}\n")
    with pytest.raises(ValueError, match="changed after the task was frozen"):
        ws.freeze()


def test_cli_distil_and_logs(tmp_path, capsys):
    logs = make_logs(tmp_path, n=120)
    assert main(["logs", str(logs)]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert [g["n"] for g in shown["groups"]] == [120, 120]
    args = ["distil", str(logs), "--name", "bank", "--root", str(tmp_path), "--group", "g1", "--delta", "0.05",
            "--reference", str(tmp_path / "ref_bank.jsonl"), "--student-system", "Classify the bank message."]
    assert main(args) == WAIT
    assert (tmp_path / "data" / "bank" / "student_system.txt").read_text().strip() == "Classify the bank message."
    assert main(["distil", "--name", "bank", "--root", str(tmp_path)]) == WAIT  # resumes without the logs
    assert main(["distil", "--name", "bad-api", "--root", str(tmp_path)]) == 2


def test_scrubbed_personal_data_never_reaches_disk(tmp_path):
    lines = [chat(BANK_SYS, f"my email is user{i}@example.com, card lost", "card_lost") for i in range(30)]
    lines += [chat(BANK_SYS, f"refund please {i}", "refund") for i in range(30)]
    logs = tmp_path / "logs.jsonl"
    logs.write_text("".join(json.dumps(x) + "\n" for x in lines))
    ws = Workspace("p", tmp_path)
    run(ws, Options(logs=[logs], requests=[]))
    written = "".join(p.read_text() for p in (tmp_path / "data").rglob("*") if p.is_file())
    assert "@example.com" not in written
    assert json.loads((ws.intake / "scrub_report.json").read_text())["entities"] == {"EMAIL": 30}
    assert len(gd.read_jsonl(ws.records)) == 31  # 30 e-mails became one input after scrubbing


def test_student_prompt_comes_from_the_task(tmp_path):
    from mikan.train.examples import STUDENT_SYSTEM, load_task, student_messages

    d = tmp_path / "t"
    d.mkdir()
    rows = [{"id": "a", "text": "x", "label": "l1"}, {"id": "b", "text": "y", "label": "l2"}]
    for name in ("train", "val", "golden"):
        (d / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (d / "labels.txt").write_text("l1\nl2\n")
    assert load_task(tmp_path, "t", "gold")["system"] == STUDENT_SYSTEM
    (d / "student_system.txt").write_text("Own prompt.\n")
    task = load_task(tmp_path, "t", "gold")
    assert task["system"] == "Own prompt."
    assert student_messages("x", task["kind"], task["system"])[0]["content"] == "Own prompt."


def test_infer_json_with_optional_null_fields():
    rows = [{"type": "ab"[i % 2], "date": None if i % 3 == 0 else f"day {i}"} for i in range(12)]
    out = infer([json.dumps(r) for r in rows])
    assert out["kind"] == "json" and out["valid"] == len(rows)
    props = out["schema"]["properties"]
    assert props["date"]["type"] == ["string", "null"]
    assert props["type"] == {"type": "string", "enum": ["a", "b"]}
    enum_null = infer([json.dumps({"type": t, "note": f"n{i}"}) for i, t in enumerate(["a", "b", None] * 4)])
    assert enum_null["kind"] == "json" and enum_null["valid"] == 12
    assert enum_null["schema"]["properties"]["type"] == {"type": ["string", "null"], "enum": ["a", "b", None]}
