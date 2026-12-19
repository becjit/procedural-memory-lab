"""Synthetic format checks only. No remote dataset, downloads or API keys required."""

import json
from dataclasses import replace
from hashlib import sha256

import pytest

from experiment.profile import retail_study as study
from experiment.profile.__main__ import main


def trace(task=0, trial=1):
    identity = f"private_{task}"
    calls = [
        {"name": "find_user_id_by_email", "arguments": {"email": "private@example.org"}},
        {"name": "get_user_details", "arguments": {"user_id": identity}},
        {"name": "get_order_details", "arguments": {"order_id": "#private"}},
    ]
    messages = [{"role": "user", "content": "private test request"}]
    for i, (call, result) in enumerate(zip(calls, [identity, {"orders": ["#private"]}, {}])):
        messages += [
            {"role": "assistant", "tool_calls": [dict(call, id=str(i))]},
            {"role": "tool", "id": str(i), "content": json.dumps(result), "error": False},
        ]
    messages.append({"role": "assistant", "content": "private final response"})
    return {
        "task_id": str(task),
        "reward": float(trial != 2),
        "success": trial != 2,
        "duration_s": trial,
        "messages": messages,
        "num_messages": len(messages),
        "tool_calls": calls,
        "tool_call_count": 3,
        "model": "Qwen/Qwen3.5-9B",
    }


def write_trials(path):
    for i in range(1, 4):
        (path / f"trial_{i}.jsonl").write_text(
            "".join(json.dumps(trace(n, i)) + "\n" for n in range(114))
        )


def test_frozen_retail_split():
    plan = study.plan()
    other = set(range(114)) - set(plan["preview"])
    ranked = sorted(other, key=lambda t: sha256(f"retail-v1:{t}".encode()).hexdigest())
    assert plan["held_out"] == sorted(ranked[70:])
    assert set(plan["preview"]) <= set(plan["discovery"])


def test_study_reproduces_and_excludes_content(tmp_path):
    write_trials(tmp_path)
    out = tmp_path / "one"
    cmd = ["subflows-retail", str(tmp_path), "--output"]
    main([*cmd, str(out)])
    results = json.loads((out / "study.json").read_text())
    assert results["held_out"]["correct"] == {"context": 306, "global_mode": 102, "last_tool": 306}
    assert results["held_out"]["tasks"] == 34
    assert results["discovery"]["overall"]["statuses"] == {"success": 160, "failed": 80}
    assert results["subflows"]["observed_edges"] == 720
    assert results["pairs"][0]["held_exact"] == 102
    assert results["pairs"][0]["held_exact_with_result_and_reward"] == 68
    assert results["pairs"][0]["discovery_distinct_tasks"] == 80
    replay = [*cmd, str(tmp_path / "two"), "--split", str(out / "split.json")]
    main(replay)
    for file in out.iterdir():
        assert "private" not in file.read_text()
        assert file.read_bytes() == (tmp_path / "two" / file.name).read_bytes()
    with pytest.raises(SystemExit):
        main([*cmd, str(out)])
    with (tmp_path / "trial_2.jsonl").open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="snapshot changed"):
        study.run(tmp_path, tmp_path / "three", out / "split.json")


@pytest.mark.parametrize("change", ["user", "missing", "wrong id", "error", "batch"])
def test_unresolved_or_interrupted_reads(change):
    row = trace()
    m = row["messages"]
    if change == "user":
        m.insert(3, {"role": "user", "content": "additional context"})
    elif change == "wrong id":
        m[2]["id"] = "wrong"
    elif change == "missing":
        m.pop(2)
    elif change == "error":
        m[2]["error"] = True
    else:
        m[1]["tool_calls"].append(m[3]["tool_calls"][0])
        del m[3]
    row["num_messages"] = len(m)
    _, _, edges = study.parse(row, 1)
    assert all(e.current != "find_user_id_by_email" or e.outcome == "Error" for e in edges)
    assert not any(e.bound and "user_id" in e.bound[1] for e in edges)


def test_no_reward_or_future_information_in_model():
    _, _, edges = study.parse(trace(), 1)
    fitted = study.fit(edges)
    assert study.fit([replace(e, task=3, success=False, arguments={}) for e in edges]) == fitted
    never_seen = replace(edges[0], current="unseen", previous="unseen")
    result = study.score(fitted, [never_seen])
    assert len(set(result["correct"].values())) == 1
    assert study.shortlist(edges * 5, edges) == []  # repeated trials count as one task


def test_ambiguous_ids_and_incorrect_predictions():
    assert study.binding("get_user_details", {"orders": ["x", "y"]}) is None
    assert study.binding("get_order_details", {"items": [{"product_id": "x"}]}) == (
        "get_product_details",
        {"product_id": "x"},
    )
    _, _, edges = study.parse(trace(), 1)
    e = edges[0]
    results = study.check_pair(
        [e, replace(e, arguments={"user_id": "wrong"}), replace(e, target="No tool")],
        e.current,
        e.target,
    )
    assert (results["next_name"], results["exact"], results["mismatches"]) == (2, 1, 2)


def test_malformed_exports(tmp_path):
    row = trace()
    row["tool_calls"] = []
    with pytest.raises(ValueError):
        study.parse(row, 1)
    write_trials(tmp_path)
    one, two = tmp_path / "trial_1.jsonl", tmp_path / "trial_2.jsonl"
    two.write_bytes(one.read_bytes())
    with pytest.raises(ValueError, match="duplicate trials"):
        study.trials(tmp_path)
    two.write_text(json.dumps(trace()) + "\n")
    with pytest.raises(ValueError, match="incomplete trial"):
        study.run(tmp_path, tmp_path / "out")


def test_context_can_beat_last_tool_without_using_future_calls():
    _, _, edges = study.parse(trace(), 1)
    a = edges[0]
    b = replace(a, previous="get_order_details", target="No tool")
    model = study.fit([a, a, b])
    hits = study.score(model, [replace(b, task=3), replace(a, task=8)])["correct"]
    assert hits == {"context": 2, "last_tool": 1, "global_mode": 1}
    assert study.score(model, [])["task_mean_accuracy"]["context"] is None


def test_conflicting_receipt_and_write_target_excluded_from_pairs():
    row = trace()
    row["messages"][4]["id"] = "0"
    _, _, edges = study.parse(row, 1)
    assert [e.current for e in edges] == ["get_order_details"]
    write = replace(edges[0], target="cancel_pending_order")
    assert not study.shortlist([write, replace(write, task=7)], [write])
    assert study.observation({"content": "Error: user unknown"}) == ("Error", None)


def test_post_run_audit_keeps_token_counts_separate_from_success(tmp_path):
    write_trials(tmp_path)
    files, _ = study.trials(tmp_path)
    row = trace(3, 2)
    row["messages"][3]["usage"] = {"prompt_tokens": 50, "completion_tokens": 7}
    row["messages"][3]["content"] = "private acknowledgement"
    files[1].write_text(json.dumps(row) + "\n")
    _, _, edges = study.parse(row, 2)
    audit = study.audit(files, study.plan(), edges)
    assert audit["detail_call_ids"]["order_id"]["shared"] == 1
    sample = audit["identity_to_account"]
    assert sample["exact"] == sample["exact_with_usage"] == sample["exact_with_text"] == 1
    assert sample["exact_in_successful_runs"] == 0
    assert sample["associated_tokens"] == {"prompt_tokens": 50, "completion_tokens": 7}
    assert "private" not in json.dumps(audit)
    row["messages"][3]["content"] = "  \n"
    files[1].write_text(json.dumps(row) + "\n")
    assert study.audit(files, study.plan(), edges)["identity_to_account"]["exact_with_text"] == 0
    assert study.audit(files, study.plan(), [])["identity_to_account"]["associated_tokens"] is None
