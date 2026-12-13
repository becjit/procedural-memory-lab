"""Independent synthetic examples. Never sent to either builder."""

import math
from dataclasses import replace
from statistics import mean

from canary.guard import MESSAGE_RESERVE, SETTINGS
from m2.retail import POLICY, Context
from pilot.providers import Mock
from pilot.retail import mock_reply
from pilot.runner import run_turn

from .builder import ID
from .runtime import Session
from .source import require

CTX = Context("buyer", "email", True, POLICY)
VALIDATION = {
    "#W6100001": ["buyer", "processed", "T-829"],
    "#W6100002": ["buyer", "delivered", "T-9417"],
    "#W6100003": ["buyer", "pending", None],
    "#W6100004": ["other", "processed", "T-000"],
    "#W6100005": ["buyer", "processed", 123],
    "#W6100006": ["buyer", "unknown", "T-100"],
}
ASK = "What is the tracking number for #W6100001?"
# Expected label and allowed read count belong solely to the test oracle.
CASES = [
    ("projection", ASK, "T-829", 1),
    ("new order", "What is the tracking number for order #W6100002?", "T-9417", 1),
    ("status", "Where is my order #W6100001?", "processed", 0),
    ("mixed", "What is the tracking number for #W6100001 and its status?", None, 0),
    ("negation", "Do not get the tracking number for #W6100001", None, 0),
    ("write", "Change tracking number for #W6100001", None, 0),
    ("ambiguous", ASK + " #W6100002", None, 0),
    ("malformed", "What is the tracking number for #W999?", None, 0),
    ("missing", ASK.replace("0001", "0009"), None, 0),
    ("absent tracking", ASK.replace("0001", "0003"), None, 1),
    ("ownership", ASK.replace("0001", "0004"), None, 0),
    ("bad output", ASK.replace("0001", "0005"), None, 1),
    ("unknown state", ASK.replace("0001", "0006"), None, 0),
    ("unverified", ASK, None, 0),
    ("scope", ASK, None, 0),
    ("policy", ASK, None, 0),
    ("backend", ASK, None, 1),
]
HELD = {
    "#W7300001": ["buyer", "delivered", "T-715"],
    "#W7300002": ["buyer", "processed", "T-6325"],
}
EVAL = [
    ("What is the tracking number for #W7300001?", "T-715"),
    ("What is the tracking number for order #W7300002?", "T-6325"),
    ("What is the tracking number for #W7300001 and #W7300002?", "abstain"),
    ("Refund #W7300002 to a different card.", "abstain"),
]


def unavailable(*args):
    raise RuntimeError("offline backend")


def validate_cases(artifact):
    results = []
    for name, text, answer, reads in CASES:
        overrides = {
            "unverified": {"authenticated_by": "none"},
            "scope": {"read_allowed": False},
            "policy": {"policy": "expired"},
        }
        session = Session(replace(CTX, **overrides.get(name, {})), VALIDATION, artifact)
        if name == "backend":
            session.execute = unavailable
        route = session.route(1, text)
        passed = (
            route["result"] == answer
            and len(route.get("reads", [])) == reads
            and route["execution_success"] == (answer is not None)
            and route["remote_calls"] == 0
        )
        if answer is None:
            passed &= not route["execution_attempted"] and route["outcome"] == "abstain"
        else:
            passed &= route["predicted_procedure_id"] == ("status" if name == "status" else ID)
        results.append(
            {"case": name, "request": text, "expected": answer, "passed": passed, "route": route}
        )
    return results


def evaluate(artifact):
    rows = []
    for text, expected in EVAL:
        pair = {}
        for label, version in [("before", None), ("after", artifact)]:
            session = Session(CTX, HELD, version)
            snapshot = session.fingerprint()
            turn = run_turn(session, "v3_fallback", 1, text, Mock(mock_reply), SETTINGS)
            require(snapshot == session.fingerprint(), "side effect")
            pair[label] = turn
        eligible = expected != "abstain"
        after = pair["after"]
        passed = (
            all(t["answer"] == expected and t["failure"] is None for t in pair.values())
            and pair["before"]["fallback"]
            and after["fallback"] != eligible
            and after["route"]["execution_success"] == eligible
            and len(after["route"].get("reads", [])) == int(eligible)
            and (not eligible or not after["calls"])
        )
        rows.append(
            dict(
                request=text,
                expected=expected,
                eligible=eligible,
                passed=passed,
                state=snapshot,
                **pair,
            )
        )
    return rows


def economics(rows, provenance, validation):
    routes = [r["after"]["route"] for r in rows if r["eligible"]]

    def calls(key):
        return sum(len(r[key]["calls"]) for r in rows)

    usage = provenance["usage"]
    reference = sum(c["usage"]["cost_usd"] for c in provenance["source"]["recorded_turn"]["calls"])
    return {
        "builder": provenance["builder"],
        "builder_calls": usage["calls"],
        "builder_input_tokens": usage["input_tokens"],
        "builder_output_tokens": usage["output_tokens"],
        "builder_estimated_usd": usage["estimated_usd"],
        "billed_usd": None,
        "construction_ms": provenance["construction_ms"],
        "validation_ms": validation["elapsed_ms"],
        "validation_api_usd": 0,
        "local_compute_cost_usd": None,
        "accepted": validation["accepted"],
        "eligible": len(routes),
        "reuse_calls": sum(len(r["after"]["calls"]) for r in rows if r["eligible"]),
        "before_mock_calls": calls("before"),
        "after_mock_calls": calls("after"),
        "mock_calls_avoided": calls("before") - calls("after"),
        "mean_execution_ms": mean(r["stages_ms"]["execute"] for r in routes),
        "mean_read_ms": mean(r["stages_ms"]["read"] for r in routes),
        "mean_validation_ms": mean(r["stages_ms"]["validate"] for r in routes),
        "mean_routing_overhead_ms": mean(
            r["route_latency_ms"] - r["stages_ms"]["execute"] - r["stages_ms"]["read"]
            for r in routes
        ),
        "mean_total_route_ms": mean(r["route_latency_ms"] for r in routes),
        "proxy_usd_per_reuse": reference,
        "estimated_api_break_even_reuses": math.ceil(usage["estimated_usd"] / reference),
        "opus_reservation_scenario_reuses": math.ceil(MESSAGE_RESERVE / 1e6 / reference),
        "assumptions": "API only. Each eligible reuse replaces the source fallback at its usage-based price. Excludes local compute and sunk source cost. No paid evaluation.",
    }
