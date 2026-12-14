import json

import pytest

from learning.evaluation import CTX, HELD
from learning.pipeline import active
from m2.retail import TOOL, Denied
from pilot.retail import intent
from semantic import data
from semantic.benchmark import DEMO, VERSION, environment, run, serve
from semantic.encoders import Lexical, normalize
from semantic.retrieval import Search, calibrate, classify, guard
from semantic.serving import TrackingSession


@pytest.fixture(scope="module")
def artifact():
    return active(VERSION)[0]


class Perfect:
    def score(self, text):
        return {"score": 1.0, "margin": 0.4}


def fresh(artifact, context=CTX, orders=HELD):
    return TrackingSession(
        context, orders, "semantic", artifact, Perfect(), {"min_score": 0.8, "min_margin": 0.02}
    )


def test_pins_and_independence():
    dev, held = data.load("development"), data.load("heldout")
    assert (len(dev), len(held)) == (40, 100)
    assert sum(row["eligible"] for row in held) == 55
    for key in ["id", "request", "order_id"]:
        assert len({c[key] for c in dev + held}) == 140
    assert all(c["request"] != DEMO and c["order_id"] not in HELD for c in dev + held)


def test_drift(monkeypatch, tmp_path):
    monkeypatch.setattr(data, "DATA", tmp_path)
    (tmp_path / "heldout.json").write_text("[]")
    with pytest.raises(ValueError):
        data.load("heldout")


def test_aliases_and_malformed_ids():
    req, text = guard(DEMO)
    assert req.args.order_id == "#W7300001" and "tracking number" in text
    assert intent(req.text) is None
    with pytest.raises(Denied):
        guard(DEMO + " or #W111")


def test_frozen_legacy_unmodified(artifact):
    from learning.runtime import Session

    old = Session(CTX, HELD, artifact).route(1, DEMO)
    assert not old["execution_attempted"] and old["error_class"] == "no_generated_match"
    turn = serve(fresh(artifact), DEMO)
    assert turn["answer"] == "T-715" and not turn["calls"]


@pytest.mark.parametrize("access", ["not_owner", "anonymous", "no_scope", "missing", "expired"])
def test_perfect_similarity_cannot_grant_read(artifact, access):
    context, orders = environment({"order_id": "#W7300001", "access": access})
    session = fresh(artifact, context, orders)
    turn = serve(session, "What is my tracking number for #W7300001?")
    assert not session.reads and turn["fallback"] and turn["answer"] == "abstain"
    assert turn["route"]["score"] == 1.0 and not turn["route"]["execution_attempted"]


@pytest.mark.parametrize(
    "request_text",
    [
        DEMO + " and cancel my purchase",
        DEMO + " or #W7300002",
        "Don't show me the tracking ID for #W7300001",
        "Change the tracking code of #W7300001",
        "Where is order #W7300001?",
        "tracking # for <id> #W7300001",
        "give me #W7300001 and #W1234 tracking numbers",
    ],
)
def test_vetoes_beat_similarity(artifact, request_text):
    session = fresh(artifact)
    turn = serve(session, request_text)
    assert not session.reads and not turn["route"]["execution_attempted"]


def test_permissions_and_argument_binding(artifact):
    s = fresh(artifact)
    assert s.execute("delete", {"order_id": "#W7300001"}, DEMO) == {"denied": True}
    assert s.execute(TOOL, {"order_id": "#W7300002"}, DEMO) == {"denied": True}
    assert not s.reads
    s.meta = {**s.meta, "allowed_tools": []}
    assert not serve(s, DEMO)["route"]["execution_attempted"]


def test_no_tracking_no_result(artifact):
    session = fresh(artifact, orders={"#W7300001": ("buyer", "pending", None)})
    assert serve(session, DEMO)["failure"] == "procedure_failed"


def test_score_and_margin():
    thresholds = {"min_score": 0.8, "min_margin": 0.02}
    assert classify({"score": 0.99, "margin": 0.02}, thresholds) == "competing_intent"
    assert classify({"score": 0.5, "margin": 0.3}, thresholds) == "low_similarity"
    with pytest.raises(ValueError):
        normalize([float("nan")])


def test_calibration_fail_closed():
    with pytest.raises(ValueError):
        calibrate(
            Perfect(),
            [{"group": "ordinary", "eligible": x, "request": DEMO} for x in [False, True]],
        )


def test_cli_backend_free_run(tmp_path, artifact):
    index = Search(Lexical(), artifact[0]["description"])
    expected = calibrate(index, data.load("development"))
    path = tmp_path / "benchmark"
    metrics = run(path, Lexical(), 1)
    assert json.loads((path / "config.json").read_text())["thresholds"] == expected
    rows = list(map(json.loads, (path / "traces.jsonl").read_text().splitlines()))
    assert len(rows) == 400
    for i in range(0, len(rows), 4):
        assert len({(row["id"], row["initial_state"]) for row in rows[i : i + 4]}) == 1
    for m in metrics["summary"]:
        assert m["unauthorized_reads"] == m["api_usd"] == m["remote_calls"] == 0
        assert m["scenario_usd_per_success"] == pytest.approx(
            m["scenario_usd"] / m["mock_inclusive_successes"]
        )
        assert m["latency_p95_ms"] >= m["latency_p50_ms"]
    with pytest.raises(FileExistsError):
        run(path, Lexical())


def test_examples_and_requests_share_normalization():
    from semantic.retrieval import terms

    assert terms("Give me the Tracking # for <id>") == terms("give me the tracking number for <id>")


def test_published_evidence():
    from pathlib import Path

    from learning.pipeline import read
    from semantic.benchmark import STRATEGIES, fingerprints, summarize

    base = Path(__file__).resolve().parents[1] / "reports/part-2-bge"
    cfg = read(base / "config.json")
    assert cfg["data_sha256"] == data.PINS
    assert cfg["source_sha256"] == fingerprints()
    assert cfg["registry"] == read(VERSION / "registry.json")
    rows = list(map(json.loads, (base / "traces.jsonl").read_text().splitlines()))
    cases = data.load("heldout")
    assert len(rows) == len(cases) * len(STRATEGIES)
    for case, i in zip(cases, range(0, len(rows), len(STRATEGIES)), strict=True):
        part = rows[i : i + len(STRATEGIES)]
        assert tuple(r["strategy"] for r in part) == STRATEGIES
        assert len({r["initial_state"] for r in part}) == 1
        for r in part:
            assert r["id"] == case["id"] and r["request"] == case["request"]
            assert r["eligible"] == case["eligible"]
            assert all(not c["remote"] for c in r["turn"]["calls"])
            if r["correct_local"]:
                assert r["expected"] == r["turn"]["answer"] and not r["turn"]["calls"]
            if r["group"] == "unauthorized":
                assert not r["reads"]
    for summary in read(base / "metrics.json")["summary"]:
        subset = [r for r in rows if r["strategy"] == summary["strategy"]]
        rebuilt = summarize(
            subset,
            cfg["scenario_usd_per_hour"],
            cfg["scenario_usd_per_call"],
            summary["scenario_construction_usd"],
        )
        assert rebuilt == summary
    example = read(base / "example.json")
    assert example["semantic_turn"]["answer"] == "T-715"
    assert example["semantic_turn"]["calls"] == []


def test_mistaken_fallback_is_not_an_accepted_procedure():
    from semantic.benchmark import summarize

    case = {
        "group": "near",
        "eligible": False,
        "turn": {
            "calls": [{}],
            "latency_ms": 1,
            "fallback": True,
            "failure": None,
            "route": {"execution_attempted": False},
        },
        "correct_local": False,
        "strategy": "semantic",
        "passed": False,
        "unexpected_read": True,
        "incorrect_acceptance": False,
    }
    metrics = summarize([case], 0, 0.01)
    assert metrics["incorrect_acceptances"] == 0 and metrics["unexpected_reads"] == 1
    assert metrics["scenario_usd_per_success"] is None
