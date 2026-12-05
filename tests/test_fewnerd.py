import json
from pathlib import Path

import pytest

from mikan import jsontask as jt
from mikan.data import fewnerd
from mikan.data.retrieve import nearest, ngrams
from mikan.eval.data import align_for_task
from mikan.tasks import TaskConfig


def test_extract_entities_io_runs():
    names = ["O", *fewnerd.ENTITY_TYPES]
    tokens = ["Alice", "Smith", "visited", "New", "York", "and", "Paris", "."]
    # person=7, location=4
    tags = [7, 7, 0, 4, 4, 0, 4, 0]
    ents = fewnerd.extract_entities(tokens, tags, names)
    assert ents == [
        {"type": "person", "text": "Alice Smith"},
        {"type": "location", "text": "New York"},
        {"type": "location", "text": "Paris"},
    ]
    schema = fewnerd.make_schema()
    assert jt.grounded({"entities": ents}, " ".join(tokens), schema) == 1.0


def test_make_splits_dedupe_leakage_and_fewshot():
    def row(i, text, ents=()):
        return {"id": f"r{i}", "text": text, "json": {"entities": list(ents)}}

    types = list(fewnerd.ENTITY_TYPES)
    train_raw = [
        row(i, f"train sentence {i} with entity {types[i % len(types)]}", [{"type": types[i % len(types)], "text": types[i % len(types)]}])
        for i in range(40)
    ]
    train_raw.append(row(40, "empty train sentence", []))
    train_raw.append(row(41, "leaked into test", []))
    train_raw.append(row(42, "leaked into val", []))
    train_raw.append(row(43, "train sentence 0 with entity art", []))  # duplicate

    val_raw = [row(100, "leaked into val", []), row(101, "leaked into test", []), row(102, "clean val 1", [])]
    test_raw = [row(200, "leaked into test", []), row(201, "clean test 1", [])]

    splits, stats = fewnerd.make_splits(
        train_raw, val_raw, test_raw, seed=0, n_train=20, n_val=5, n_golden=5, fewshot_per_type=2
    )
    assert stats["train_leaked_into_test_removed"] == 1
    assert stats["train_overlapping_val_removed"] == 1
    assert stats["train_duplicates_removed"] == 1
    assert stats["val_leaked_into_test_removed"] == 1
    gold_texts = {r["text"] for r in splits["golden"]}
    val_texts = {r["text"] for r in splits["val"]}
    train_texts = {r["text"] for r in splits["train"]}
    fs_texts = {r["text"] for r in splits["fewshot"]}
    assert not (gold_texts & (val_texts | train_texts | fs_texts))
    assert not (val_texts & (train_texts | fs_texts))
    assert not (train_texts & fs_texts)
    # every entity type + an empty example covered at rank 0
    rank0 = [r for r in splits["fewshot"] if r["rank"] == 0]
    covered = {e["type"] for r in rank0 for e in r["json"]["entities"]}
    assert covered == set(types)
    assert any(not r["json"]["entities"] for r in rank0)


def test_cjk_ngrams_and_retrieval():
    toks = ngrams("明日の東京の天気は晴れです")
    assert "東" in toks and "東 京" in toks
    pool = [
        {"id": "p1", "text": "東京の天気は晴れ"},
        {"id": "p2", "text": "音楽を再生して"},
    ]
    demos = nearest(pool, [{"id": "q1", "text": "明日の東京の天気"}], k=2)
    assert demos[0][0] == "p1"


def test_fewnerd_task_config_and_data():
    repo = Path(__file__).resolve().parents[1]
    task = TaskConfig.load(repo / "tasks" / "fewnerd.yaml")
    assert task.kind == "json" and task.delta == 0.03
    golden = repo / "data" / "fewnerd" / "golden.jsonl"
    if not golden.exists():
        pytest.skip("Few-NERD not prepared")
    rows = [json.loads(line) for line in golden.read_text().splitlines()]
    al = align_for_task(task, rows, {"gold": [{"id": r["id"], "pred": jt.to_json(r["json"])} for r in rows]})
    assert al.json_summary["gold"]["exact_match"] == 1.0
    assert al.json_summary["gold"]["grounded_rate"] == 1.0


def test_fewnerd_teacher_instruction_loaded():
    from mikan.prompts import retrieved_systems, task_setup

    repo = Path(__file__).resolve().parents[1]
    d = repo / "data" / "fewnerd"
    if not (d / "teacher_instruction.txt").exists():
        pytest.skip("Few-NERD not prepared")
    assert "Few-NERD coarse types" in task_setup(d, shots=1)["system"]
    rows = [json.loads(line) for line in (d / "val.jsonl").read_text().splitlines()[:2]]
    assert "Few-NERD coarse types" in retrieved_systems(d, rows, 8)[0]


def test_ascii_tokens_match_the_original_tokenizer():
    import re

    old = re.compile(r"[a-z0-9']+")
    for text in ["Wake me up at 7_30 am, don't forget!", "set an alarm for 5:45", "what's the weather in N.Y.?"]:
        assert ngrams(text)[: len(old.findall(text.lower()))] == old.findall(text.lower())
    assert ngrams("café au lait")[:3] == ["café", "au", "lait"]
    assert ngrams("東京の天気")[:5] == ["東", "京", "の", "天", "気"]


def test_teacher_parts_boundary(tmp_path):
    from mikan.intake.runs import load_split

    (tmp_path / "train.jsonl").write_text("".join(json.dumps({"id": str(i)}) + "\n" for i in range(9000)))
    assert len(load_split(tmp_path, "train_part1")) == 8127  # default: the MASSIVE runs
    (tmp_path / "parts.json").write_text('{"train_part1_end": 8500}')
    assert len(load_split(tmp_path, "train_part1")) == 8500 and len(load_split(tmp_path, "train_part2")) == 500
    splits = {"train": [0] * 12000, "val": [0] * 2000, "golden": [0] * 3000}
    assert fewnerd.balanced_parts(splits) == {"train_part1_end": 8500}
    (tmp_path / "parts.json").write_text('{"train_part1_end": 0}')
    with pytest.raises(ValueError):
        load_split(tmp_path, "train_part1")


def test_modal_batch_builds_the_same_prompts_as_kaggle(tmp_path):
    """The Modal batch job rebuilds prompts from shipped files; they must hash like the local (Kaggle) build."""
    pytest.importorskip("modal")
    from mikan.intake.modal_predict import ship_files
    from mikan.intake.vllm_predict import build_job

    d = Path(__file__).resolve().parents[1] / "data" / "fewnerd"
    if not (d / "retrieved.jsonl").exists():
        pytest.skip("Few-NERD not prepared")
    local = build_job(d, ["smoke"], 0, 8)
    remote_dir = tmp_path / d.name
    remote_dir.mkdir()
    for name, blob in ship_files(d).items():
        (remote_dir / name).write_bytes(blob)
    remote = build_job(remote_dir, ["smoke"], 0, 8)
    assert remote["prompt_sha256"] == local["prompt_sha256"] and remote["texts"] == local["texts"]
    assert len(local["system"]) == 50 and remote["max_len"] == local["max_len"]
    with pytest.raises(ValueError):
        build_job(Path(__file__).resolve().parents[1] / "data" / "banking77", ["smoke"], 1, 8)
