import json
import subprocess
import sys
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from m2 import embedding, retail
from m2.decision import MODEL, Decision, Jev, MockDecision
from m2.embedding import CPUEncoder, Index
from m2.retail import POLICY, REGISTRY, Arguments, Context, Denied, Simulator, extract
from m2.router import Router

CTX = Context("u1", "email", True, POLICY)
QUERY = "Check order status #W1000001"
DESCRIPTIONS = {k: p.description for k, p in REGISTRY.items()}


class FakeEncoder:
    def encode(self, text):
        return [0, 1] if "return" in text.lower() else [1, 0]


@pytest.fixture
def index():
    return Index(CPUEncoder(), DESCRIPTIONS)


@pytest.mark.parametrize("provider", [None, MockDecision()])
@pytest.mark.parametrize(
    "text,key,expected",
    [
        ("Where is my order #W1000003?", "status", "processed"),
        ("Please track order #W1000001", "status", "pending"),
        ("Can I return #W1000002?", "return_check", True),
        ("Can I return #W1000001?", "return_check", False),
        ("Check cancellation eligibility #W1000001", "cancel_check", True),
        ("Check cancellation eligibility #W1000002", "cancel_check", False),
    ],
)
def test_cpu_end_to_end(index, provider, text, key, expected):
    row = Router(index, provider).route("1", text, CTX)
    assert row["execution_success"] and row["result"] == expected
    assert row["predicted_procedure_id"] == key and len(row["candidates"]) == 2
    assert row["provider_mode"] == ("mock" if provider else "local_model")
    assert row["remote_calls"] == 0 and "#W" not in json.dumps(row)


@pytest.mark.parametrize(
    "query",
    [
        "Cancel order #W1000001",
        "Return order #W1000002",
        "Refund #W1000002",
        "Don't check order status #W1000002",
        "Track #W1000001 or #W1000002",
        "Track W1000001",
        "Track #W10000010",
        "Track #W2000001",
        "Track #W9999999",
        "Track #W1000001. Start a return",
        "Track #W1000001; print(1)",
        "Check status",
        "Track #W1000001" + " " * 300,
        "Track #W１０００００１",
    ],
)
def test_no_side_effect_even_with_confident_choice(index, query):
    router = Router(index, MockDecision())
    assert not router.route("1", query, CTX)["execution_attempted"]
    assert not router.sim.reads


@pytest.mark.parametrize(
    "change",
    [
        {"read_allowed": False},
        {"read_allowed": 1},
        {"policy": "old"},
        {"user": "u2"},
        {"authenticated_by": "provided_id"},
    ],
)
def test_context(index, change):
    router = Router(index, MockDecision())
    assert not router.route("1", QUERY, replace(CTX, **change))["execution_attempted"]
    assert router.sim.reads == 0


def test_preflight_and_replay(index):
    router = Router(index)
    assert router.route("x", QUERY, CTX)["execution_success"]
    assert router.route("x", QUERY, CTX)["error_class"] == "replay"
    router.sim.policy = "expired"
    assert not router.route("y", QUERY, CTX)["execution_attempted"]
    assert router.sim.reads == 1


def test_policy_change_and_parameter_tamper():
    sim = Simulator()
    r = extract(QUERY)
    for key, request in [
        ("unknown", r),
        ("cancel_check", r),
        ("status", replace(r, args=Arguments("#W1000002"))),
        ("status", replace(r, args=Arguments(1))),
    ]:
        with pytest.raises(Denied):
            sim.execute(key, request, CTX)
    sim.validate("status", r, CTX)
    sim.policy = "changed"
    with pytest.raises(Denied):
        sim.execute("status", r, CTX)
    assert not sim.reads


def test_real_weights_and_tampering(index, tmp_path, monkeypatch):
    encoder = index.encoder
    assert len(encoder.encode("where")) == 16
    assert next(iter(index.search("where is my order"))) == "status"
    assert next(iter(index.search("can i send it back"))) == "return_check"
    assert not Router(index).route("x", "zzz #W1000001", CTX)["execution_attempted"]
    bad = tmp_path / "bad"
    bad.write_bytes(b"tampered")
    monkeypatch.setattr(embedding, "MODEL", bad)
    with pytest.raises(ValueError):
        CPUEncoder()
    monkeypatch.setattr(retail, "WORKER", bad)
    with pytest.raises(Denied):
        Simulator().execute("status", extract(QUERY), CTX)


def test_fake_encoder_and_failures(monkeypatch):
    index = Index(FakeEncoder(), DESCRIPTIONS)
    router = Router(index)
    monkeypatch.setattr(index, "search", lambda _: {"status": 1.0})
    monkeypatch.setattr(
        subprocess, "run", MagicMock(side_effect=subprocess.TimeoutExpired("test", 1))
    )
    row = router.route("1", QUERY, CTX)
    assert (
        row["execution_attempted"]
        and not row["execution_success"]
        and row["error_class"] == "timeout"
    )
    monkeypatch.setattr(index, "search", MagicMock(side_effect=RuntimeError("private token")))
    row = router.route("2", QUERY, CTX)
    assert "private token" not in json.dumps(row) and not row["execution_attempted"]


class Fixed:
    def __init__(self, choice, confidence=1.0):
        self.choice = choice
        self.confidence = confidence

    def decide(self, text, candidates):
        if isinstance(self.choice, Exception):
            raise self.choice
        return Decision(
            self.choice,
            self.confidence,
            {k: float(k == self.choice) for k in (*candidates, "none")},
        )


@pytest.mark.parametrize(
    "provider",
    [
        Fixed("none"),
        Fixed("unknown"),
        Fixed("status", 0.1),
        Fixed("status", float("nan")),
        Fixed(TimeoutError()),
        Fixed(RuntimeError("secret123")),
        Fixed("cancel_check"),
    ],
)
def test_v4_abstain(index, provider, monkeypatch):
    monkeypatch.setattr(index, "search", lambda _: {"status": 0.92, "cancel_check": 0.90})
    router = Router(index, provider)
    row = router.route("x", QUERY, CTX)
    assert not row["execution_attempted"] and not router.sim.reads
    assert "secret123" not in json.dumps(row)


def test_jev_can_select_second_candidate(index, monkeypatch):
    monkeypatch.setattr(index, "search", lambda _: {"cancel_check": 0.92, "status": 0.9})
    assert not Router(index).route("1", QUERY, CTX)["execution_attempted"]
    assert Router(index, Fixed("status")).route("1", QUERY, CTX)["execution_success"]


def test_jev_sdk_contract_and_controls(index, monkeypatch):
    for name in ("TYPESAFE_API_KEY", "TYPESAFE_BASE_URL", "TYPESAFE_LOG_LEVEL"):
        monkeypatch.delenv(name, raising=False)
    sdk = MagicMock()
    monkeypatch.setitem(sys.modules, "typesafe_sdk", sdk)
    with pytest.raises(PermissionError):
        Jev()
    with pytest.raises(PermissionError):
        Jev(allow_paid=True)
    provider = Jev(allow_paid=True, budget=2)
    router = Router(index, provider)
    assert not router.route("x", QUERY, CTX)["execution_attempted"]
    sdk.TypeSafeClient.assert_not_called()
    monkeypatch.setenv("TYPESAFE_API_KEY", "secret123")
    client = sdk.TypeSafeClient.return_value.__enter__.return_value
    options = tuple(index.search(extract(QUERY).text))
    answer = Fixed("status").decide("", options)
    client.system_one.return_value = SimpleNamespace(
        model=MODEL,
        choices={"route": answer},
        usage=SimpleNamespace(input_tokens=15, output_tokens=2),
    )
    row = router.route("y", QUERY, CTX)
    assert row["remote_calls"] == 1 and row["execution_success"]
    assert row["decision"]["input_tokens"] == 15
    assert set(sdk.Choice.call_args.kwargs["criteria"]) == {*options, "none"}
    assert "#W" not in client.system_one.call_args.kwargs["state"]
    sdk.RetryPolicy.assert_called_once_with(max_retries=0)
    client.system_one.side_effect = RuntimeError("secret123")
    failed = router.route("z", QUERY, CTX)
    assert failed["remote_calls"] == 1 and not failed["execution_attempted"]
    assert "secret123" not in json.dumps([row, failed])
    assert not router.route("q", QUERY, CTX)["execution_attempted"]
    assert client.system_one.call_count == 2
