import csv
import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from pilot import providers
from pilot.__main__ import main
from pilot.contracts import Prompt
from pilot.providers import Anthropic, Failed, Settings, invoke

SETTINGS = Settings("claude-opus-4-6", 512, 4, 1, 3)
PROMPT = Prompt("policy", "query")


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "secret-canary")
    connection = MagicMock()
    monkeypatch.setattr(providers, "HTTPSConnection", connection)
    monkeypatch.setattr(providers.time, "sleep", lambda _: None)
    return connection.return_value


def response(status=200, answer='{"answer":"abstain"}'):
    r = MagicMock(status=status)
    r.read.return_value = json.dumps(
        {
            "content": [{"type": "text", "text": answer}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 20, "output_tokens": 8},
        }
    )
    return r


def test_anthropic_retry_and_accounting(client):
    client.getresponse.side_effect = [response(429), response()]
    calls = []
    model = Anthropic(SETTINGS, allow_paid=True, budget=2)
    assert invoke(model, SETTINGS, PROMPT, calls) == {"answer": "abstain"}
    assert len(calls) == 2 and calls[1]["usage"]["input_tokens"] == 20
    assert calls[1]["usage"]["cost_usd"] is None
    assert calls[0]["error"] == "transient" and model.remaining == 0
    assert "secret-canary" not in json.dumps(calls)
    body = json.loads(client.request.call_args.args[2])
    assert body["model"] == SETTINGS.model and body["max_tokens"] == SETTINGS.max_tokens
    with pytest.raises(Failed, match="budget"):
        invoke(model, SETTINGS, PROMPT, calls)
    assert len(calls) == client.request.call_count == 2


def test_no_auth_or_implicit_calls(client, monkeypatch):
    with pytest.raises(PermissionError):
        Anthropic(SETTINGS, budget=1)
    with pytest.raises(PermissionError):
        Anthropic(SETTINGS, allow_paid=True)
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    with pytest.raises(PermissionError):
        Anthropic(SETTINGS, allow_paid=True, budget=1)
    client.request.assert_not_called()


@pytest.mark.parametrize("code,count", [(400, 1), (401, 1), (500, 2), (529, 2)])
def test_bounded_failures(client, code, count):
    client.getresponse.return_value = response(code)
    calls = []
    with pytest.raises(Failed):
        invoke(Anthropic(SETTINGS, allow_paid=True, budget=10), SETTINGS, PROMPT, calls)
    assert len(calls) == count


def test_no_duplicate_after_ambiguous_timeout(client):
    client.getresponse.side_effect = TimeoutError("secret-canary")
    calls = []
    with pytest.raises(Failed, match="timeout"):
        invoke(Anthropic(SETTINGS, allow_paid=True, budget=5), SETTINGS, PROMPT, calls)
    assert len(calls) == 1 and "secret-canary" not in json.dumps(calls)


def test_invalid_answer_has_usage(client):
    client.getresponse.return_value = response(200, "invalid")
    calls = []
    assert invoke(Anthropic(SETTINGS, allow_paid=True, budget=1), SETTINGS, PROMPT, calls) == {}
    assert calls[0]["usage"]["output_tokens"] == 8


@pytest.mark.parametrize(
    "flags",
    [
        ["--allow-paid-api"],
        ["--llm", "anthropic"],
        ["--llm", "anthropic", "--allow-paid-api"],
        ["--jev", "live", "--jev-budget", "2"],
        ["--jev", "live", "--allow-paid-api"],
        ["--allow-paid"],
    ],
)
def test_cli_fails_closed(flags, client, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["pilot", *flags])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    client.request.assert_not_called()


def test_cli_offline_outputs(tmp_path, client, monkeypatch):
    config = Path("pilot.toml").resolve()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TYPESAFE_API_KEY", "secret-canary")
    monkeypatch.setattr(sys, "argv", ["pilot", "--config", str(config), "--run-id", "paired"])
    main()
    d = tmp_path / "artifacts/paired"
    files = {p.name: p.read_text() for p in d.iterdir()}
    assert "secret-canary" not in str(files)
    assert len(files["traces.jsonl"].splitlines()) == 30
    assert len(list(csv.DictReader(files["metrics.csv"].splitlines()))) == 3
    assert json.loads(files["metrics.json"])["official_score"] is None
    with pytest.raises(SystemExit):
        main()
    client.request.assert_not_called()
