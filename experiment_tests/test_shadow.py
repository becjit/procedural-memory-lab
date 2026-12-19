"""Part 3E regression checks. No third-party downloads or live calls."""

import json
from dataclasses import replace

import pytest

from experiment.profile.__main__ import main
from experiment.shadow import learning, simulation, study
from experiment_tests.test_retail_study import trace

CASES = json.loads((learning.ROOT / "cases.json").read_bytes())
CONFIG = json.loads((learning.ROOT / "protocol.json").read_bytes())
SPEC = {
    "sources": sorted(learning.study.LOOKUPS),
    "target": "get_user_details",
    "argument": "user_id",
    "when": {"order_reference": False},
}


def example(n=0):
    r = trace(n)
    r["messages"][4]["content"] = json.dumps({"user_id": f"private_{n}", "orders": []})
    return next(learning.examples(r, 1))


def test_automatic_selection_changes_with_evidence():
    rows = [example(i) for i in range(10)]
    assert learning.discover(rows, CONFIG)["spec"]["when"] == {}
    assert learning.discover(
        rows
        + [
            replace(
                e,
                prefix=replace(e.prefix, flags={**e.prefix.flags, "order_reference": True}),
                action=None,
            )
            for e in rows
        ],
        CONFIG,
    )["spec"]["when"] == {"order_reference": False}
    assert learning.discover(rows + [replace(e, action=None) for e in rows], CONFIG)["spec"] is None
    for invalid in [
        rows[:1] * 10,
        [replace(e, success=False) for e in rows],
        [replace(e, receipt_ok=False) for e in rows],
        [replace(e, action=["cancel_order", e.action[1]]) for e in rows],
    ]:
        with pytest.raises(ValueError):
            learning.discover(invalid, CONFIG)


def test_prefix_uses_only_earlier_user_turns():
    r = trace()
    r["messages"][-1].update(role="user", content="Check #W1000001")
    first = next(learning.examples(r, 1))
    assert not first.prefix.flags["order_reference"]
    r["messages"][0]["content"] = "Check #W1000001"
    assert next(learning.examples(r, 1)).prefix.flags["order_reference"]


@pytest.mark.parametrize(
    "bad",
    [
        {"target": "cancel_order"},
        {"argument": "order_id"},
        {"when": {"order_reference": 1}},
        {"when": {"future_reward": True}},
        {"sources": ["write"]},
        {"python": "pass"},
    ],
)
def test_worker_fails_closed(bad):
    with pytest.raises(ValueError):
        learning.propose({**SPEC, **bad}, example().prefix)


def test_matches_require_tool_only_and_matching_receipt():
    e = example()
    held = [
        e,
        replace(e, text=True),
        replace(e, receipt_ok=False),
        replace(e, prefix=replace(e.prefix, value=None)),
    ]
    summary, events = study.shadow(held, SPEC)
    assert summary["learned"]["exact"] == 1
    assert summary["learned"]["disagreements"] == 2
    assert summary["learned"]["lookup_errors"] == 1
    assert "private_" not in json.dumps(events)


@pytest.mark.parametrize("mode", simulation.MODES)
def test_denials_never_read_even_on_fallback(mode):
    req, store = simulation.fixture(CASES["evaluation"][0])
    for change in (
        {"verified": False},
        {"scope": False},
        {"permission": False},
        {"policy": "old"},
        {"principal": "other"},
        {"source": "write"},
        {"resolved": None},
    ):
        answer, log = simulation.execute(mode, SPEC, replace(req, **change), store)
        assert answer == "denied" and not log["reads"]
    req, store = simulation.fixture(CASES["evaluation"][7])
    for text in ("#W7800008X", "#W7800008 and #W9999999", "#W7800008-other"):
        assert simulation.execute(mode, SPEC, replace(req, text=text), store)[0] == "denied"


def test_candidate_execution_and_bounded_recovery():
    rows = simulation.run_cases(CASES["validation"], "learned", SPEC)
    assert simulation.passed(rows)
    transient = next(r for r in rows if r["fault"] == "transient")
    assert [r["by"] for r in transient["reads"]] == ["local", "agent"]
    assert transient["attempts"] == 2 and transient["correct"]
    assert not simulation.passed(
        simulation.run_cases(CASES["validation"], "learned", {**SPEC, "target": "write"})
    )


def test_equal_grade_and_full_cost_including_failures():
    results, latencies, rows = study.simulate(CASES["evaluation"], SPEC)
    assert all(r["graded_correct"] == 23 and r["answered"] == 10 for r in results.values())
    assert results["learned"]["failed_reads"] == 5
    assert results["learned"]["mock_calls"] == results["handwritten"]["mock_calls"] == 6
    assert results["agent"]["mock_calls"] == 16
    rates = {**CONFIG["economics"], "usd_per_second": 0, "future_tasks": 1}
    costs = study.project(results, latencies, rates, 1)
    assert costs["learned"]["usd_per_answer"] > costs["agent"]["usd_per_answer"]
    assert costs["learned"]["variable_per_task"] == pytest.approx((6 * 0.00532 + 15 * 0.00001) / 24)
    assert study.decision(
        {"learned": {"proposed": 1, "disagreements": 0}}, results, rows, costs
    ).startswith("Reject on projected")
    costs = study.project(
        results,
        latencies,
        {**rates, "usd_per_million_prompt": 0, "usd_per_million_completion": 0},
        1,
    )
    assert costs["learned"]["break_even_tasks"] is None


def test_cli_rejects_changed_files(tmp_path):
    for i in range(1, 4):
        (tmp_path / f"trial_{i}.jsonl").write_text(str(i))
    with pytest.raises(SystemExit):
        main(["shadow-retail", str(tmp_path), "--output", str(tmp_path / "out")])
    assert not (tmp_path / "out").exists()


def test_shadow_cli_offline_with_separate_partitions(tmp_path, monkeypatch):
    # Only the I/O snapshot verifier is replaced. Fit, worker, validation, grading and
    # cost computation all run against independent task IDs without network access.
    directory = tmp_path / "source"
    directory.mkdir()
    for trial in range(1, 4):
        with (directory / f"trial_{trial}.jsonl").open("w") as stream:
            for index in range(13):
                row = trace(index, trial)
                row["messages"][4]["content"] = json.dumps({"user_id": f"private_{index}"})
                if index % 2:
                    row["tool_calls"][0]["name"] = "find_user_id_by_name_zip"
                    row["messages"][1]["tool_calls"][0]["name"] = "find_user_id_by_name_zip"
                if index == 12:
                    row["messages"][3]["content"] = "Additional explanation"
                stream.write(json.dumps(row) + "\n")
    files, hashes = study.retail.trials(directory)
    snapshot = {"files": hashes, "strict": {"discovery": list(range(12)), "held_out": [12]}}
    monkeypatch.setattr(study, "verify", lambda source: (files, snapshot))
    output = tmp_path / "shadow"
    main(["shadow-retail", str(directory), "--output", str(output)])
    metrics = json.loads((output / "metrics.json").read_text())
    assert metrics["historical"]["learned"]["disagreements"] == 3
    assert metrics["decision"].startswith("Reject automatic")
    assert metrics["same_simulated_outcomes"]
    assert metrics["paid_calls"] == 0
    assert len((output / "executions.jsonl").read_text().splitlines()) == 72
    assert "private_" not in "".join(p.read_text() for p in output.iterdir())
    assert json.loads((output / "candidate.json").read_text())["registered"] is False
    with pytest.raises(SystemExit):
        main(["shadow-retail", str(directory), "--output", str(output)])
