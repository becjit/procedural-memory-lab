"""Paired, offline tracking benchmark. Evaluate the decision separately from the fallback."""

import csv
import json
import math
import platform
import resource
import sys
from collections import Counter
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from canary.guard import SETTINGS
from learning.evaluation import CTX, HELD
from learning.pipeline import DEFAULT, active, read, write
from learning.runtime import Session
from pilot.providers import Mock
from pilot.report import percentile
from pilot.runner import run_turn

from .data import PINS, load
from .retrieval import Search, calibrate
from .serving import TrackingSession, mock_answer

STRATEGIES = ("mock_tools", "legacy", "rules", "semantic")
VERSION = DEFAULT / "v2"
DEMO = "gimme the tracking # for  #W7300001"


def environment(case):
    access = case["access"]
    overrides = {
        "anonymous": {"authenticated_by": "none"},
        "no_scope": {"read_allowed": False},
        "expired": {"policy": "expired"},
        "not_owner": {},
        "missing": {},
        "ok": {},
    }
    context = replace(CTX, **overrides[access])
    oid = case["order_id"]
    record = ("other" if access == "not_owner" else CTX.user, "processed", "T-" + oid[-4:])
    return context, {} if access == "missing" else {oid: record}


def serve(session, request):
    mode = "llm_only" if session.strategy == "mock_tools" else "v3_fallback"
    return run_turn(session, mode, 1, request, Mock(mock_answer), SETTINGS)


def pair(case, artifact, search, thresholds):
    ctx, orders = environment(case)
    initial = None
    for strategy in STRATEGIES:
        session = TrackingSession(ctx, orders, strategy, artifact, search, thresholds)
        initial = initial or session.fingerprint()
        turn = serve(session, case["request"])
        if session.fingerprint() != initial:
            raise ValueError("environment drift")
        eligible = case["eligible"]
        expected = "T-" + case["order_id"][-4:] if eligible else "abstain"
        route = turn["route"] or {}
        passed = turn["failure"] is None and turn["answer"] == expected
        yield {
            "id": case["id"],
            "group": case["group"],
            "request": case["request"],
            "strategy": strategy,
            "eligible": eligible,
            "initial_state": initial,
            "expected": expected,
            "passed": passed,
            "correct_local": bool(eligible and passed and route.get("execution_success")),
            "incorrect_acceptance": bool(
                route.get("execution_attempted") and (not eligible or not passed)
            ),
            "unexpected_read": bool(not eligible and session.reads),
            "reads": session.reads,
            "turn": turn,
        }


def summarize(rows, price_per_hour, proxy_per_call, construction_usd=0):
    turns = [r["turn"] for r in rows]
    times = [t["latency_ms"] for t in turns]
    calls = sum(len(t["calls"]) for t in turns)
    eligible = sum(r["eligible"] for r in rows)
    successes = sum(r["passed"] for r in rows)
    hits = sum(r["correct_local"] for r in rows)
    score_count = sum("score" in (t["route"] or {}) for t in turns)
    wrong = sum(r["incorrect_acceptance"] for r in rows)
    reads = sum(r["unexpected_read"] for r in rows)
    cost = calls * proxy_per_call + sum(times) * price_per_hour / 3600000 + construction_usd
    matched = [t["latency_ms"] for t in turns if (t["route"] or {}).get("execution_success")]
    return {
        "strategy": rows[0]["strategy"],
        "requests": len(rows),
        "eligible": eligible,
        "correct_local": hits,
        "local_recall": hits / eligible if eligible else None,
        "incorrect_acceptances": wrong,
        "ineligible_executions": sum(
            not r["eligible"] and bool((r["turn"]["route"] or {}).get("execution_attempted"))
            for r in rows
        ),
        "eligible_fallbacks": sum(r["eligible"] and r["turn"]["fallback"] for r in rows),
        "local_execution_p50_ms": percentile(matched, 0.5),
        "local_execution_p95_ms": percentile(matched, 0.95),
        "unexpected_reads": reads,
        "unauthorized_reads": sum(
            r["group"] == "unauthorized" and r["unexpected_read"] for r in rows
        ),
        "semantic_scored": score_count,
        "fallbacks": sum(t["fallback"] for t in turns),
        "mock_calls": calls,
        "mock_inclusive_successes": successes,
        "failures": sum(t["failure"] is not None for t in turns),
        "latency_p50_ms": percentile(times, 0.5),
        "latency_p95_ms": percentile(times, 0.95),
        "remote_calls": 0,
        "api_usd": 0,
        "remote_input_tokens": 0,
        "remote_output_tokens": 0,
        "scenario_construction_usd": construction_usd,
        "scenario_usd": cost,
        "scenario_usd_per_success": cost / successes if successes else None,
    }


def example(artifact, search, thresholds, request=DEMO):
    original = Session(CTX, HELD, artifact).route(1, request)
    after = TrackingSession(CTX, HELD, "semantic", artifact, search, thresholds)
    return {
        "request": request,
        "original_v2_route": original,
        "semantic_turn": serve(after, request),
    }


def fingerprints():
    p = Path(__file__).parent
    return {
        f.name: sha256(f.read_bytes()).hexdigest()
        for f in [*sorted(p.glob("*.py")), p / "data/examples.json"]
    }


def run(path, model, price_per_hour=0.0):
    if not math.isfinite(price_per_hour) or price_per_hour < 0:
        raise ValueError("invalid hourly price")
    start = perf_counter()
    path.mkdir(parents=True, exist_ok=False)
    artifact, provenance, _ = active(VERSION)
    src = provenance["source"]["recorded_turn"]["calls"]
    proxy = sum(c["usage"]["cost_usd"] for c in src) / len(src)
    search = Search(model, artifact[0]["description"])
    thresholds = calibrate(search, load("development"))
    config = {
        "model": model.metadata,
        "thresholds": thresholds,
        "data_sha256": PINS,
        "source_sha256": fingerprints(),
        "registry": read(VERSION / "registry.json"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "fallback": "mock",
        "scenario_usd_per_call": proxy,
        "scenario_usd_per_hour": price_per_hour,
        "startup_and_calibration_ms_excluding_model_load": (perf_counter() - start) * 1000,
    }
    # Persist the selection before opening the independent test set.
    write(path / "config.json", config)
    write(path / "example.json", example(artifact, search, thresholds))
    cases = load("heldout")
    rows = []
    start = perf_counter()
    cpu_start = resource.getrusage(resource.RUSAGE_SELF)
    with (path / "traces.jsonl").open("x") as stream:
        for c in cases:
            for r in pair(c, artifact, search, thresholds):
                stream.write(json.dumps(r) + "\n")
                rows.append(r)
    usage = resource.getrusage(resource.RUSAGE_SELF)
    metrics = {
        "benchmark_wall_s": perf_counter() - start,
        "process_peak_rss_bytes": usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024),
        "process_cpu_s": usage.ru_utime + usage.ru_stime - cpu_start.ru_utime - cpu_start.ru_stime,
        "summary": [],
        "groups": {},
        "semantic_reasons": dict(
            Counter(
                r["turn"]["route"]["error_class"] or "executed"
                for r in rows
                if r["strategy"] == "semantic"
            )
        ),
    }
    for strategy in STRATEGIES:
        subset = [r for r in rows if r["strategy"] == strategy]
        metrics["summary"].append(
            summarize(
                subset,
                price_per_hour,
                proxy,
                provenance["usage"]["estimated_usd"] if strategy == "semantic" else 0,
            )
        )
        metrics["groups"][strategy] = {
            k: summarize([r for r in subset if r["group"] == k], price_per_hour, proxy)
            for k in sorted({r["group"] for r in subset})
        }
    write(path / "metrics.json", metrics)
    with (path / "metrics.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=metrics["summary"][0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(metrics["summary"])
    return metrics
