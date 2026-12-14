import json
import sys
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from experiment import __main__ as cli
from experiment import providers
from experiment.config import adapter, load_plan
from experiment.runner import run
from learning.builder import Mock
from learning.pipeline import read
from pilot.contracts import Prompt
from pilot.providers import Failed
from semantic.encoders import Lexical
from semantic.serving import mock_answer


def plan(name):
    return load_plan(Path("configs") / (name + ".yaml"))


@pytest.fixture(autouse=True)
def guard(monkeypatch):
    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "COMPAT_API_KEY"):
        monkeypatch.delenv(name, raising=False)

    def offline(*args, **kwargs):
        pytest.fail("network forbidden")

    monkeypatch.setattr(providers, "HTTPSConnection", offline)
    monkeypatch.setattr(providers, "HTTPConnection", offline)


@pytest.mark.parametrize(
    "name", ["mock", "bge", "sentence-transformers", "qwen", "openai", "anthropic", "local"]
)
def test_preflight(name, monkeypatch, capsys):
    monkeypatch.setattr(
        sys, "argv", ["experiment", "--config", f"configs/{name}.yaml", "--preflight"]
    )
    cli.main()
    assert json.loads(capsys.readouterr().out)["plan"] == plan(name).public()


@pytest.mark.parametrize(
    "data",
    [
        "llm: {provider: mock}\nllm: {provider: mock}",
        "llm: {provider: mock, api_key: secret}",
        "llm: {provider: anthropic, model: foo}",
        "llm: {provider: openai, base_url: http://external.example/v1, model: foo}",
        "llm: {provider: openai, base_url: 'http://localhost:1337/v1?token=foo', model: foo}",
        "llm: {provider: mock}\nmax_usd: .nan",
        "llm: {provider: mock}\nlimit: true",
        "llm: {provider: mock}\nmax_calls: -2",
        "llm: {provider: mock}\nembedding: {provider: huggingface, model: x, revision: main}",
    ],
)
def test_bad_config(data, tmp_path):
    if "embedding:" not in data:
        data += "\nembedding: {provider: mock}"
    f = tmp_path / "bad.yaml"
    f.write_text(data + "\nbuilder: {provider: registered}\n")
    with pytest.raises(ValueError):
        load_plan(f)


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"paid": True},
        {"approved": Decimal("0.1")},
        {"paid": True, "approved": Decimal(1)},
        {"paid": True, "approved": Decimal("0.1")},
    ],
)
def test_hosted_requires_explicit_gate_and_key(kwargs, tmp_path):
    with pytest.raises(ValueError):
        run(tmp_path / "out", plan("openai"), **kwargs)
    assert not (tmp_path / "out").exists()


def test_offline_candidate(tmp_path):
    dest = tmp_path / "x"
    cfg = replace(plan("mock"), limit=3)
    rows = run(dest, cfg)
    assert len(rows) == 4 and all(r["requests"] == 3 for r in rows)
    assert read(dest / "candidate/validation.json")["accepted"]
    assert not (dest / "candidate/registry.json").exists()
    assert read(dest / "budget.json")["api_requests"] == 0
    with pytest.raises(FileExistsError):
        run(dest, cfg)


def fake(spec, path, body):
    payload = json.loads(body)
    response = {"model": payload["model"]}
    if path == "/embeddings":
        return {
            **response,
            "data": [{"embedding": Lexical().encode(payload["input"])}],
            "usage": {"prompt_tokens": 5},
        }
    text = json.loads(payload["messages"][-1]["content"])
    if "observation" in text:
        action = Mock().propose(text, None, {})
    else:
        action = mock_answer(Prompt("", text["request"], tuple(text["observations"])))
    if path == "/messages":
        assert payload["thinking"]["display"] == "summarized"
        return {
            **response,
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 120, "output_tokens": 20},
            "content": [
                {"type": "thinking", "thinking": "summary", "signature": "omit-this"},
                {"type": "text", "text": json.dumps(action)},
            ],
        }
    assert path == "/chat/completions"
    assert ("max_tokens" if spec.local else "max_completion_tokens") in payload
    return {
        **response,
        "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(action)}}],
        "usage": {"prompt_tokens": 120, "completion_tokens": 20},
    }


@pytest.mark.parametrize("name", ["local", "openai", "anthropic"])
def test_configured_models(name, tmp_path, monkeypatch):
    config = replace(plan(name), limit=2)
    if name == "anthropic":
        config = replace(config, embedding=plan("mock").embedding)
    if name == "openai":
        config = replace(config, builder=config.llm)
    if name == "local":
        with pytest.raises(ValueError):
            run(tmp_path / "missing", config)
        flags = {"local": True}
    else:
        monkeypatch.setenv(config.llm.key_env, "private-fixture")
        flags = {"paid": True, "approved": Decimal(str(config.max_usd))}
    monkeypatch.setattr(providers, "post", fake)
    target = tmp_path / "run"
    rows = run(target, config, **flags)
    totals = read(target / "budget.json")
    assert totals["status"] == "complete"
    assert totals["api_requests"] == sum(row["api_requests"] for row in rows)
    assert totals["estimated_usd"] == pytest.approx(sum(row["estimated_api_usd"] for row in rows))
    assert all(r["successes"] == 2 for r in rows)
    assert rows[0]["model_calls"] == 4
    assert read(target / "candidate/provenance.json")["builder"] == config.builder.provider
    logs = "".join(f.read_text() for f in target.rglob("*") if f.is_file())
    assert "private-fixture" not in logs and "omit-this" not in logs
    if name == "anthropic":
        assert read(target / "candidate/provenance.json")["usage"]["provider_summary"][
            "summaries"
        ] == ["summary"]


@pytest.mark.parametrize(
    "error",
    ["cap", "call_limit", "timeout", "missing_usage", "invalid_vector", "wrong_model", "bad_json"],
)
def test_stop_and_reconcile(error, monkeypatch, tmp_path):
    cfg = plan("openai")
    if error == "cap":
        cfg = replace(cfg, max_usd=0.000001)
    if error == "call_limit":
        cfg = replace(cfg, max_calls=1)
    calls = []

    def post(*args):
        calls.append(args[1])
        if error == "timeout":
            raise TimeoutError("secret")
        response = fake(*args)
        if error == "missing_usage":
            del response["usage"]
        if error == "wrong_model":
            response["model"] = "unexpected"
        if error == "invalid_vector":
            response["data"][0]["embedding"] = [float("nan")]
        if error == "bad_json" and args[1] == "/chat/completions":
            response["choices"][0]["message"]["content"] = "not json"
        return response

    monkeypatch.setattr(providers, "post", post)
    monkeypatch.setenv("OPENAI_API_KEY", "fixture")
    with pytest.raises(Failed):
        run(tmp_path / "out", cfg, paid=True, approved=Decimal(str(cfg.max_usd)))
    budget = read(tmp_path / "out/budget.json")
    assert budget["status"] == "stopped"
    if error in ("timeout", "missing_usage", "wrong_model"):
        assert budget["estimated_usd"] is None
    assert len(calls) == (0 if error == "cap" else 72 if error == "bad_json" else 1)
    assert "secret" not in (tmp_path / "out/events.jsonl").read_text()


def test_custom_remote_key_and_request_path(monkeypatch):
    cfg = adapter(
        "llm",
        {
            "provider": "openai",
            "model": "org/model:1",
            "base_url": "https://service.example/v1",
            "input_per_million": 1,
            "output_per_million": 2,
        },
    )
    monkeypatch.setenv("OPENAI_API_KEY", "openai-only")
    monkeypatch.setenv("COMPAT_API_KEY", "compat-only")
    connection = MagicMock()
    connection.getresponse.return_value.status = 200
    connection.getresponse.return_value.read.return_value = b"{}"
    monkeypatch.setattr(providers, "HTTPSConnection", lambda *a, **kw: connection)
    providers.post(cfg, "/chat/completions", b"{}")
    args = connection.request.call_args.args
    assert args[1] == "/v1/chat/completions" and args[-1]["Authorization"] == "Bearer compat-only"
    assert "openai-only" not in str(args)
