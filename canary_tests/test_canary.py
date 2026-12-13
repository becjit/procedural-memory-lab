import json
import sys
from unittest.mock import MagicMock

import pytest

from canary import __main__ as cli
from canary import guard, transport
from pilot.contracts import Prompt
from pilot.providers import Failed
from pilot.retail import mock_reply

KEY = "sk-ant-" + "fake_canary_credential" * 2
APPROVE = ["live", "--allow-paid-api", "--approve-live-usd", "5"]


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(
        transport, "HTTPSConnection", lambda *a, **kw: pytest.fail("real HTTP forbidden")
    )


def test_literal_dotenv_only(tmp_path, monkeypatch):
    path = tmp_path / ".env"
    path.write_text('OTHER=$(echo nope)\nexport ANTHROPIC_API_KEY="' + KEY + '" # test\n')
    assert transport.credential(tmp_path) == KEY
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY + "shell")
    assert transport.credential(tmp_path) == KEY + "shell"
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    path.write_text("ANTHROPIC_API_KEY=$(echo bad)")
    assert transport.credential(tmp_path) is None


@pytest.mark.parametrize(
    "flags",
    [
        ["live"],
        ["live", "--allow-paid-api"],
        ["live", "--approve-live-usd", "5"],
        ["live", "--allow-paid-api", "--approve-live-usd", "6"],
        ["rehearse", "--allow-paid-api"],
        ["preflight", "--approve-live-usd", "5"],
        ["live", "--allow-paid", "--approve-live-usd", "5"],
    ],
)
def test_no_partial_approval(monkeypatch, flags):
    monkeypatch.setattr(sys, "argv", ["canary", *flags])
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 2


def test_budget_and_token_limits(tmp_path, monkeypatch):
    budget = guard.Budget(guard.Journal(tmp_path))
    for _ in range(4):
        ref = budget.reserve("11", "llm_only", 1, 100)
        budget.settle(ref, 1)
    assert budget.reserved == 4 * guard.MESSAGE_RESERVE
    with pytest.raises(Failed, match="task_call"):
        budget.reserve("11", "llm_only", 1, 100)
    with pytest.raises(Failed, match="closed"):
        budget.reserve("11", "v4_fallback", 1, 100)
    with pytest.raises(Failed, match="payload"):
        budget.reserve("25", "llm_only", 1, 9000)
    monkeypatch.setattr(guard, "TASK_OUTPUT", 4096)
    with pytest.raises(Failed, match="task_token"):
        budget.reserve("11", "v3_fallback", 1, 100)
    monkeypatch.setattr(guard, "TASK_INPUT", 100)
    with pytest.raises(Failed, match="task_token"):
        budget.reserve("25", "llm_only", 1, 100)


def test_absolute_cap_before_dispatch(tmp_path, monkeypatch):
    budget = guard.Budget(guard.Journal(tmp_path))
    budget.reserved = guard.CAP - guard.MESSAGE_RESERVE + 1
    with pytest.raises(Failed, match="dollar_limit"):
        transport.Metered(budget, "25", "v3_fallback", 1, key=KEY).complete(Prompt("x", "y"))
    assert budget.tasks["25"].calls == 0
    monkeypatch.setattr(guard, "CAP", 5_000_001)
    with pytest.raises(Failed, match="plan_over_budget"):
        guard.plan()


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    original = cli.preflight
    root = cli.ROOT

    def check():
        with monkeypatch.context() as local:
            local.setattr(cli, "ROOT", root)
            return original()

    monkeypatch.setattr(cli, "preflight", check)
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["canary", *APPROVE])
    return tmp_path / "artifacts" / cli.LIVE_ID


def test_no_key(isolated):
    with pytest.raises(SystemExit):
        cli.main()
    assert not isolated.exists()


def test_mocked_transport_command(isolated, monkeypatch, capsys):
    (cli.ROOT / ".env").write_text("ANTHROPIC_API_KEY=" + KEY)
    client = MagicMock()
    monkeypatch.setattr(transport, "HTTPSConnection", lambda *a, **kw: client)

    def response():
        _, endpoint, raw = client.request.call_args.args
        body = json.loads(raw)
        assert body["model"] == "claude-opus-5-5"
        assert client.request.call_args.kwargs["headers"]["x-api-key"] == KEY
        last = json.loads((isolated / "events.jsonl").read_text().splitlines()[-1])
        if endpoint == "/v1/messages/count_tokens":
            assert last["event"] == "reserved"
            data = {"input_tokens": 300}
        else:
            assert endpoint == "/v1/messages" and last["event"] == "dispatch"
            assert body["max_tokens"] == 1024 and body["output_config"] == {"effort": "low"}
            assert body["service_tier"] == "standard_only"
            visible = json.loads(body["messages"][0]["content"])
            reply = mock_reply(
                Prompt(body["system"], visible["request"], tuple(visible["observations"]))
            )
            data = {
                "model": body["model"],
                "stop_reason": "end_turn",
                "content": [
                    {"type": "thinking", "thinking": "PRIVATE"},
                    {"type": "text", "text": json.dumps(reply)},
                ],
                "usage": {"input_tokens": 300, "output_tokens": 25, "service_tier": "standard"},
            }
        r = MagicMock(status=200)
        r.read.return_value = json.dumps(data)
        return r

    client.getresponse.side_effect = response
    cli.main()
    files = {p.name: p.read_text() for p in isolated.iterdir()}
    assert KEY not in str(files) + capsys.readouterr().out and "PRIVATE" not in str(files)
    rows = [json.loads(line) for line in files["traces.jsonl"].splitlines()]
    assert [(r["task_id"], r["mode"]) for r in rows] == [
        (task, mode) for task in guard.IDS for mode in guard.MODES
    ]
    assert all(r["grade"]["task_success"] for r in rows)
    assert len({r["settings_hash"] for r in rows}) == 1
    assert rows[0]["initial_state"] == rows[1]["initial_state"]
    report = json.loads(files["budget.json"])
    assert report["estimated_usd"] == pytest.approx(0.017)
    assert report["messages"] == report["count_checks"] == 10
    assert report["billed_usd"] is None
    with pytest.raises(SystemExit):
        cli.main()
    assert client.request.call_count == 20


@pytest.mark.parametrize("failure", ["count", "timeout", "unknown_usage", "model", "http"])
def test_fail_closed_and_preserve_trace(isolated, monkeypatch, failure):
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)

    def fake(key, path, payload):
        if path.endswith("count_tokens"):
            return {"input_tokens": 2049 if failure == "count" else 1}
        if failure == "timeout":
            raise TimeoutError(KEY)
        if failure == "http":
            raise Failed("http_429")
        return {"model": "other" if failure == "model" else guard.SETTINGS.model}

    monkeypatch.setattr(transport, "post", fake)
    with pytest.raises(SystemExit):
        cli.main()
    totals = json.loads((isolated / "budget.json").read_text())
    assert totals["status"] == "stopped" and totals["estimated_usd"] is None
    assert totals["messages"] == (0 if failure == "count" else 1)
    assert (
        totals["unresolved_reservation"] and totals["reserved_usd"] == guard.MESSAGE_RESERVE / 1e6
    )
    assert KEY not in (isolated / "events.jsonl").read_text()


@pytest.mark.parametrize(
    "override",
    [
        {"input_tokens": 4097},
        {"output_tokens": 1025},
        {"output_tokens": True},
        {"input_tokens": -1},
        {"service_tier": "priority"},
        {"cache_creation_input_tokens": 1},
    ],
)
def test_usage_must_fit_reservation(override):
    data = {
        "model": guard.SETTINGS.model,
        "usage": {"input_tokens": 200, "output_tokens": 10, **override},
    }
    with pytest.raises(Failed):
        transport.parse(data)


def test_rehearsal_never_uses_key(isolated, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    monkeypatch.setattr(sys, "argv", ["canary", "rehearse"])
    cli.main()
    assert not isolated.exists()
    dry = next(isolated.parent.glob("opus-55-dry-*"))
    budget = json.loads((dry / "budget.json").read_text())
    assert budget["estimated_usd"] is None and budget["messages"] == budget["count_checks"] == 0


def test_frozen_drift_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    (tmp_path / "canary").mkdir()
    (tmp_path / "canary/pins.json").write_text('{"test":"wrong"}')
    (tmp_path / "test").write_text("different")
    with pytest.raises(Failed, match="mismatch"):
        cli.preflight()
