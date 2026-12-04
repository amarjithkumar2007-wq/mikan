import json

import pytest

from mikan.intake.logs import Skip, group_calls, parse_record, read_logs, read_requests, strip_shared_wrapper, template_key

SYS = "You classify messages into one intent.\n\nIntents:\n- a\n- b"


def openai_chat(text, out, system=SYS, finish="stop"):
    return {"request": {"model": "gpt-x", "messages": [{"role": "system", "content": system},
                                                       {"role": "user", "content": text}]},
            "response": {"choices": [{"message": {"role": "assistant", "content": out}, "finish_reason": finish}]}}


def anthropic_msg(text, out, system=SYS):
    return {"request": {"model": "claude-x", "system": [{"type": "text", "text": system}],
                        "messages": [{"role": "user", "content": [{"type": "text", "text": text}]}]},
            "response": {"type": "message", "content": [{"type": "text", "text": out}], "stop_reason": "end_turn"}}


def test_each_format_reads_to_the_same_call():
    fmt, c = parse_record(openai_chat("where is my card", "a"))
    assert fmt == "openai_chat" and (c.template, c.input, c.output, c.model) == (SYS, "where is my card", "a", "gpt-x")
    fmt, c2 = parse_record(anthropic_msg("where is my card", "a"))
    assert fmt == "anthropic_messages" and (c2.template, c2.input, c2.output) == (c.template, c.input, c.output)
    fmt, c3 = parse_record({"input": "where is my card", "output": "a", "system": SYS})
    assert fmt == "generic" and (c3.template, c3.input) == (SYS, "where is my card")

    oa_req = {"custom_id": "r1", "body": {"model": "gpt-x", "messages": [{"role": "system", "content": SYS},
                                                                         {"role": "user", "content": "where is my card"}]}}
    oa_out = {"custom_id": "r1", "response": {"status_code": 200, "body": {"choices": [
        {"message": {"content": "a"}, "finish_reason": "stop"}]}}, "error": None}
    fmt, c4 = parse_record(oa_out, {"r1": oa_req})
    assert fmt == "openai_batch" and (c4.template, c4.input, c4.output) == (SYS, "where is my card", "a")

    an_req = {"custom_id": "r1", "params": {"system": SYS, "messages": [{"role": "user", "content": "where is my card"}]}}
    an_out = {"custom_id": "r1", "result": {"type": "succeeded", "message": {"type": "message",
                                                                             "content": [{"type": "text", "text": "a"}]}}}
    fmt, c5 = parse_record(an_out, {"r1": an_req})
    assert fmt == "anthropic_batch" and (c5.input, c5.output) == ("where is my card", "a")


def test_failed_and_non_text_calls_are_skipped_and_counted(tmp_path):
    tool = openai_chat("x", None)
    tool["response"]["choices"][0]["message"] = {"tool_calls": [{"id": "t"}]}
    lines = [openai_chat("ok", "a"), tool, {"request": {"messages": []}, "response": {"choices": []}, "error": "boom"},
             {"custom_id": "z", "result": {"type": "errored"}}, openai_chat("long", "a", finish="length")]
    path = tmp_path / "logs.jsonl"
    path.write_text("".join(json.dumps(x) + "\n" for x in lines))
    calls, stats = read_logs([path], requests={"z": {"custom_id": "z", "params": {}}})
    assert [c.input for c in calls] == ["ok", "long"]
    assert stats.skipped == {"no_text_reply": 1, "error": 1, "batch_errored": 1} and stats.truncated == 1
    with pytest.raises(Skip):
        parse_record({"input": "x", "output": None})
    with pytest.raises(ValueError, match="unknown log format"):
        parse_record({"foo": 1})
    with pytest.raises(ValueError, match="batch input"):
        parse_record({"custom_id": "z", "result": {}})


def test_earlier_turns_belong_to_the_template():
    rec = {"request": {"messages": [
        {"role": "system", "content": SYS}, {"role": "user", "content": "ex"}, {"role": "assistant", "content": "a"},
        {"role": "user", "content": "query"}]}, "response": {"choices": [{"message": {"content": "b"}}]}}
    _, c = parse_record(rec)
    assert c.input == "query" and c.template.startswith(SYS) and "[assistant] a" in c.template


def test_grouping_by_first_paragraph_dedupe_and_conflicts():
    other = "You parse requests into frames.\n\nExamples: ..."
    calls = [parse_record(openai_chat(t, o, system=s))[1] for t, o, s in [
        ("Where is my card", "a", SYS), ("where is my  card", "a", SYS.replace("- b", "- b\n- c")),  # same task
        ("refund", "b", SYS), ("refund", "a", SYS), ("refund", "b", SYS),  # conflicting duplicates: majority wins
        ("wake me at nine", "{}", other)]]
    groups = group_calls(calls)
    assert [len(g.records) for g in groups] == [2, 1]
    big = groups[0]
    assert big.duplicates == 3 and big.conflicts == 1
    assert {r["text"]: r["output"] for r in big.records}["refund"] == "b"
    assert template_key(SYS) == template_key(SYS + "\n- extra")
    assert len({r["id"] for r in big.records}) == 2


def test_shared_wrapper_is_stripped_only_on_whole_lines():
    inputs = [f"Classify this message:\n{t}\nAnswer with the label." for t in ["card lost", "where refund"] * 15]
    prefix, suffix = strip_shared_wrapper(inputs)
    assert prefix == "Classify this message:\n" and suffix == "\nAnswer with the label."
    assert strip_shared_wrapper(["where is it", "where can I"] * 15) == ("", "")  # no whole shared line
    assert strip_shared_wrapper(inputs[:5]) == ("", "")  # too few to be sure


def test_read_requests_rejects_duplicates(tmp_path):
    p = tmp_path / "req.jsonl"
    p.write_text(json.dumps({"custom_id": "a"}) + "\n" + json.dumps({"custom_id": "a"}) + "\n")
    with pytest.raises(ValueError, match="duplicate custom_id"):
        read_requests([p])
