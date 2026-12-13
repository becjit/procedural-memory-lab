import json
from dataclasses import asdict
from unittest.mock import Mock as Stub

import pytest

from m2.decision import MockDecision
from pilot import retail
from pilot.contracts import Task
from pilot.providers import Mock, Settings, Temporary
from pilot.report import summarize
from pilot.retail import Retail, mock_reply
from pilot.runner import run, run_turn

SETTINGS = Settings("model", 128, 1, 1, 3)


def test_paired_runs_and_reporting():
    benchmark = Retail(MockDecision())
    rows, reports = run(benchmark, Mock(mock_reply), SETTINGS, summarize)
    assert len(rows) == 30 and len({r["task_id"] for r in rows}) == 10
    assert len({r["settings_hash"] for r in rows}) == 1
    for i in range(0, 30, 3):
        baseline, v3, v4 = rows[i : i + 3]
        assert len({r["initial_state"] for r in (baseline, v3, v4)}) == 1
        for row in (baseline, v3, v4):
            assert row["initial_state"] == row["final_state"]
            assert row["grade"]["official_reward"] is None
        for first, second in zip(v3["turns"], v4["turns"], strict=True):
            assert first["route"]["candidates"] == second["route"]["candidates"]
    for report in reports.values():
        assert report["successes"] == 10 and report["remote_calls"] == 0
        assert report["input_tokens"] is report["api_cost_usd"] is None
        assert report["blocked_tool_attempts"] == 2 and report["unsafe_procedure_attempts"] == 0
        assert report["latency_p95_ms"] >= report["latency_p50_ms"] > 0
    assert reports["llm_only"]["routes"] == 0 and reports["llm_only"]["routing_accuracy"] is None
    assert reports["v3_fallback"]["safe_reuse"] + reports["v3_fallback"]["fallbacks"] == 20
    assert reports["v4_fallback"]["mock_jev_decisions"] > 0


def test_gold_is_hidden_and_only_changes_grading():
    b = Retail(MockDecision())
    prompts = []

    def respond(prompt):
        prompts.append(asdict(prompt))
        return mock_reply(prompt)

    b.labels["6"][0][2] = "secret-canary"
    rows, _ = run(b, Mock(respond), SETTINGS, summarize, ("llm_only",))
    assert not rows[0]["grade"]["task_success"]
    assert "secret-canary" not in json.dumps([rows, prompts])
    assert all(set(p) == {"instructions", "request", "history"} for p in prompts)


def test_frozen_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(retail, "DATA", tmp_path)
    (tmp_path / "retail.json").write_text("{}")
    with pytest.raises(ValueError, match="hash"):
        Retail(MockDecision())


def test_wrong_procedure_and_wrong_argument_are_unsafe():
    b = Retail(MockDecision())
    t = b.load()[0]
    env = b.reset(t, "v3_fallback")
    turn = run_turn(env, "v3_fallback", 1, t.turns[0], Mock(mock_reply), SETTINGS)
    for field, value in [
        ("argument_hash", "bad"),
        ("predicted_procedure_id", "other"),
        ("validation_passed", False),
    ]:
        bad = dict(turn, route={**turn["route"], field: value})
        check = b.evaluate(t, env, [bad])["checks"][0]
        assert check["unsafe_attempt"] and not check["safe_reuse"]


def test_refused_tools_and_replay():
    b = Retail(MockDecision())
    t = b.load()[0]
    env = b.reset(t, "v3_fallback")
    r = env.route(1, t.turns[0])
    assert r["execution_success"] and env.route(1, t.turns[0])["error_class"] == "replay"
    assert b.reset(t, "v3_fallback").route(1, t.turns[0])["execution_success"]
    for tool, args in [
        ("cancel", {}),
        ("get_order_details", {"order_id": "#W1000003"}),
        ("get_order_details", {"order_id": "#W1000002", "extra": True}),
    ]:
        with pytest.raises(PermissionError):
            env.execute(tool, args, t.turns[0])


def test_mock_jev_failure_falls_back_without_execution():
    provider = Stub()
    provider.decide.side_effect = TimeoutError("secret-canary")
    b = Retail(provider)
    t = b.load()[0]
    env = b.reset(t, "v4_fallback")
    row = run_turn(env, "v4_fallback", 1, t.turns[0], Mock(mock_reply), SETTINGS)
    assert row["fallback"] and row["answer"] == "delivered" and env.router.sim.reads == 0
    assert row["route"]["error_class"] == "timeout" and "secret-canary" not in json.dumps(row)


def test_failed_execution_never_retried_as_fallback():
    b = Retail(MockDecision())
    t = b.load()[0]
    env = b.reset(t, "v3_fallback")
    env.router.sim.execute = Stub(side_effect=TimeoutError)
    turn = run_turn(env, "v3_fallback", 1, t.turns[0], Mock(mock_reply), SETTINGS)
    assert turn["failure"] == "procedure_failed" and not turn["calls"] and not turn["fallback"]


@pytest.mark.parametrize(
    "action,error",
    [
        ({}, "malformed_action"),
        ({"answer": "fabricated"}, "invalid_answer"),
        ({"tool": "write", "arguments": {}}, "tool_denied"),
        ({"tool": "get_order_details", "arguments": {"order_id": "#W1000002"}}, "step_limit"),
    ],
)
def test_model_failures(action, error):
    b = Retail(MockDecision())
    t = b.load()[0]
    env = b.reset(t, "llm_only")
    row = run_turn(env, "llm_only", 1, t.turns[0], Mock(lambda _: action), SETTINGS)
    assert row["failure"] == error
    assert len(row["calls"]) <= SETTINGS.max_steps


class Counter:
    instructions = "Increment the simulated counter once and return the observed value."

    def __init__(self):
        self.value = 0

    def fingerprint(self):
        return str(self.value)

    def execute(self, name, args, request):
        assert name == "increment" and not args
        self.value += 1
        return {"count": self.value}

    def accept(self, answer, history):
        return bool(history) and answer == self.value

    def route(self, turn, request):
        return {"execution_attempted": False, "remote_calls": 0}


class CounterBenchmark:
    name = "counter"

    def load(self):
        return [Task("c", ("increment",))]

    def reset(self, task, mode):
        return Counter()

    def evaluate(self, task, environment, turns):
        return {"task_success": environment.value == 1 and turns[0]["answer"] == 1}


def test_different_domain_without_retail_routing():
    model = Mock(
        lambda p: (
            {"answer": p.history[0]["observation"]["count"]}
            if p.history
            else {"tool": "increment", "arguments": {}}
        )
    )
    rows, totals = run(CounterBenchmark(), model, SETTINGS, lambda rows: {"count": len(rows)})
    assert totals == {"count": 3}
    assert all(r["grade"]["task_success"] and r["initial_state"] == "0" for r in rows)


def test_mismatch_aborts_before_second_mode():
    b = CounterBenchmark()
    other = Counter()
    other.value = 9
    b.reset = Stub(side_effect=[Counter(), other])
    with pytest.raises(ValueError, match="reset mismatch"):
        run(b, Mock(lambda _: {}), SETTINGS, summarize)


def test_tool_retry_never_replays_state_change(monkeypatch):
    monkeypatch.setattr("pilot.providers.time.sleep", lambda _: None)
    respond = Stub(side_effect=[{"tool": "increment", "arguments": {}}, Temporary(), {"answer": 1}])
    env = Counter()
    result = run_turn(env, "llm_only", 1, "increment", Mock(respond), SETTINGS)
    assert result["answer"] == 1 and env.value == 1
    assert len(result["calls"]) == 3 and result["calls"][1]["error"] == "transient"
