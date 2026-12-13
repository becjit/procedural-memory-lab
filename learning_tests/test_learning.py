import json
import sys

import pytest

from canary import transport
from learning import __main__ as cli
from learning import builder, pipeline
from learning.builder import Mock, Opus, provider_summary
from learning.evaluation import CASES, HELD, VALIDATION
from learning.pipeline import active, build, read, register, reuse, validate
from learning.runtime import interpret
from learning.source import SAVED, capture
from m2.retail import Denied


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(transport, "credential", lambda root: "test-key")
    monkeypatch.setattr(transport, "post", lambda *a: pytest.fail("HTTP disabled"))


@pytest.fixture
def candidate(tmp_path):
    dest = tmp_path / "v1"
    build(dest, Mock())
    return dest


def test_source_receipts_and_recovery():
    s = capture()
    assert s["action"]["arguments"] == {"order_id": "#W1000003"}
    assert s["answer"] == "T-301" and s["evaluator"]["task_success"]
    assert s["recorded_turn"]["route"]["error_class"] == "intent_mismatch"
    assert len(s["recorded_turn"]["calls"]) == 2
    assert not s["provider_summary"]["summaries"]
    assert not set(HELD) & set(VALIDATION)


@pytest.mark.parametrize("which", ["action", "observation", "grade", "prompt", "request"])
def test_corrupt_source(tmp_path, which):
    row = json.loads(SAVED.read_text())
    turn = row["turns"][1]
    if which == "action":
        turn["tools"][0]["action_hash"] = "x"
    if which == "observation":
        turn["tools"][0]["observation"]["tracking"] = "x"
    if which == "grade":
        row["grade"]["task_success"] = False
    if which == "prompt":
        turn["calls"][1]["prompt_hash"] = "x"
    if which == "request":
        turn["request_hash"] = "x"
    config = read(SAVED.with_name("config.json"))
    config["run_id"] = "custom"
    (tmp_path / "config.json").write_text(json.dumps(config))
    path = tmp_path / "test.jsonl"
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError):
        capture(path)


def test_lifecycle(candidate):
    with pytest.raises(FileExistsError):
        build(candidate, Mock())
    with pytest.raises(FileNotFoundError):
        register(candidate)
    source = (candidate / "procedure.py").read_text()
    assert "#W1000003" not in source and "T-301" not in source
    report = validate(candidate)
    assert report["accepted"] and len(report["results"]) == len(CASES)
    with pytest.raises(FileNotFoundError):
        active(candidate)
    register(candidate)
    metrics = reuse(candidate)
    assert metrics["mock_calls_avoided"] == 4 and metrics["reuse_calls"] == 0
    assert metrics["estimated_api_break_even_reuses"] == 0
    assert metrics["opus_reservation_scenario_reuses"] == 13
    for row in map(json.loads, (candidate / "reuse.jsonl").read_text().splitlines()):
        assert row["passed"] and row["before"]["fallback"]
        assert not row["after"]["calls"] if row["eligible"] else row["after"]["fallback"]
    with pytest.raises(FileExistsError):
        register(candidate)


@pytest.mark.parametrize(
    "file",
    [
        "procedure.py",
        "tests/cases.json",
        "manifest.yaml",
        "validation.json",
        "registry.json",
        "provenance.json",
    ],
)
def test_registry_drift(candidate, file):
    validate(candidate)
    register(candidate)
    path = candidate / file
    path.write_text("{}")
    with pytest.raises((Denied, KeyError, ValueError)):
        active(candidate)


@pytest.mark.parametrize(
    "code",
    [
        "import os",
        "def run(:",
        "while True: pass",
        "def run(order_id,get_order_details): return 'T-301'",
        "def run(order_id,get_order_details): return get_order_details(order_id=order_id)['status']",
        "def run(order_id,get_order_details): return get_order_details(order_id='fixed')['tracking']",
        "def run(order_id,get_order_details): return open('/etc/passwd').read()",
        "def run(order_id,get_order_details): return __import__('socket').socket()",
        "x" * 300,
    ],
)
def test_reject_program(candidate, code):
    (candidate / "procedure.py").write_text(code)
    with pytest.raises(Denied):
        validate(candidate)
    assert not read(candidate / "rejection.json")["accepted"]
    assert (candidate / "procedure.py").read_text() == code
    with pytest.raises(ValueError):
        register(candidate)


def test_receipt_binding(candidate):
    cap = {
        "tool": "get_order_details",
        "arguments": {"order_id": "wrong"},
        "observation": {"tracking": "T-499"},
    }
    with pytest.raises(Denied):
        interpret(
            (candidate / "procedure.py").read_text(),
            parameters={"order_id": "#W8888888"},
            capability=cap,
        )


def test_invalid_builder(tmp_path):
    class Bad(Mock):
        def propose(self, *args):
            return {**super().propose(*args), "tool": "unauthorized"}

    with pytest.raises(ValueError):
        build(tmp_path / "v1", Bad())
    assert "unauthorized" in (tmp_path / "v1/events.jsonl").read_text()
    assert not (tmp_path / "v1/registry.json").exists()


def test_provider_does_not_fabricate_missing_summary():
    assert provider_summary(
        {
            "content": [
                {"type": "thinking", "thinking": "", "signature": "xyz"},
                {"type": "redacted_thinking", "data": "xyz"},
            ]
        }
    ) == {"status": "not_returned", "summaries": [], "redacted_blocks": 1}


@pytest.mark.parametrize(
    "flags",
    [
        ["--builder", "opus"],
        ["--allow-paid-api"],
        ["--approve-live-usd", "0.05"],
        ["--builder", "opus", "--allow-paid-api"],
    ],
)
def test_gate(flags, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["learning", "build", *flags])
    with pytest.raises(SystemExit) as err:
        cli.main()
    assert err.value.code == 2
    with pytest.raises(ValueError):
        Opus()


@pytest.mark.parametrize("outcome", ["ok", "timeout", "count", "usage", "cap", "invalid"])
def test_mocked_opus_command(tmp_path, monkeypatch, outcome):
    path = tmp_path / "v2"
    monkeypatch.setattr(cli, "LIVE", path)
    monkeypatch.setattr(pipeline, "LIVE", path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "learning",
            "build",
            "--builder",
            "opus",
            "--allow-paid-api",
            "--approve-live-usd",
            "0.05",
        ],
    )
    if outcome == "cap":
        monkeypatch.setattr(builder, "CAP_MICROUSD", 1)
    calls = []

    def fake(key, endpoint, payload):
        calls.append(endpoint)
        if endpoint.endswith("count_tokens"):
            return {"input_tokens": 2049 if outcome == "count" else 200}
        if outcome == "timeout":
            raise TimeoutError("test-key")
        request = json.loads(payload)
        assert request["thinking"] == {"type": "adaptive", "display": "summarized"}
        assert request["max_tokens"] == 1024
        example = json.loads(request["messages"][0]["content"])
        spec = Mock().propose(example, None, {})
        return {
            "model": request["model"],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 200, "output_tokens": 1025 if outcome == "usage" else 100},
            "content": [
                {
                    "type": "thinking",
                    "thinking": "provider summary",
                    "signature": "secret-signature",
                },
                {"type": "text", "text": "{}" if outcome == "invalid" else json.dumps(spec)},
            ],
        }

    monkeypatch.setattr(transport, "post", fake)
    if outcome == "ok":
        cli.main()
        p = read(path / "provenance.json")
        assert p["usage"]["provider_summary"]["summaries"] == ["provider summary"]
        assert p["usage"]["estimated_usd"] == pytest.approx(0.0028)
        validate(path)
        register(path)
        assert reuse(path)["estimated_api_break_even_reuses"] == 1
    else:
        with pytest.raises(SystemExit):
            cli.main()
        assert not read(path / "rejection.json")["accepted"]
    with pytest.raises(SystemExit):
        cli.main()
    assert len(calls) == {"count": 1, "cap": 0}.get(outcome, 2)
    eventlog = (path / "events.jsonl").read_text()
    assert "test-key" not in eventlog and "secret-signature" not in eventlog


def test_source_summary_if_exported(tmp_path):
    config = read(SAVED.with_name("config.json"))
    config["run_id"] = "other"
    (tmp_path / "config.json").write_text(json.dumps(config))
    row = json.loads(SAVED.read_text())
    row["turns"][1]["calls"][0]["provider_summary"] = {"summaries": ["exported summary"]}
    trace = tmp_path / "traces.jsonl"
    trace.write_text(json.dumps(row))
    assert capture(trace)["provider_summary"]["summaries"] == ["exported summary"]


def test_refuse_forged_acceptance(candidate, monkeypatch):
    validate(candidate)
    monkeypatch.setattr(pipeline, "validate_cases", lambda artifact: [{"passed": False}])
    with pytest.raises(ValueError):
        register(candidate)
    assert not (candidate / "registry.json").exists()


def test_reject_symlink(candidate):
    code = candidate / "procedure.py"
    code.rename(candidate / "other")
    code.symlink_to(candidate / "other")
    with pytest.raises(ValueError):
        validate(candidate)
    assert not read(candidate / "validation.json")["accepted"]
