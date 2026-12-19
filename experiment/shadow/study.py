"""Part 3E. Offline proposals, independent simulated execution and a cost sensitivity test."""

import csv
import json
from collections import Counter
from math import ceil
from time import perf_counter

from experiment.profile import retail_customers as customers
from experiment.profile import retail_study as retail
from experiment.profile.claude import table
from experiment.profile.report import page_header
from experiment.profile.split import digest

from .learning import ROOT, SPLIT, discover, partition, propose
from .simulation import MODES, passed, run_cases


def verify(source):
    files, hashes = retail.trials(source)
    original = json.loads(customers.BASELINE.read_bytes())
    frozen = json.loads(SPLIT.read_bytes())
    if hashes != original["files"] or hashes != frozen["files"]:
        raise ValueError("trial files differ from Part 3D")
    expected, _ = customers.freeze(files, original)
    if expected != frozen:
        raise ValueError("customer partition mismatch")
    return files, frozen


def shadow(rows, spec):
    # Historical rows have no independent authorization evidence. Only compare proposals.
    traces = []
    for r in rows:
        p = r.prefix
        manual = ["get_user_details", {"user_id": p.value}] if p.value else None
        selected = manual if not p.flags["order_reference"] else None
        learned = propose(spec, p)
        for mode, action in (
            ("unconditional", manual),
            ("handwritten", selected),
            ("learned", learned),
        ):
            exact = r.matches(action)
            traces.append(
                {
                    "mode": mode,
                    "trial": r.trial,
                    "task": r.task,
                    "position": r.position,
                    "source": p.source,
                    "flags": p.flags,
                    "lookup_ok": bool(p.value),
                    "proposed": bool(action),
                    "observed": r.action[0] if r.action else "reply",
                    "exact": exact,
                    "same_call": bool(action and action == r.action),
                    "next_text": r.text,
                    "result_owner_matches": r.receipt_ok,
                    "original_success": r.success,
                    "prompt_tokens": r.usage.get("prompt_tokens") if exact else None,
                    "completion_tokens": r.usage.get("completion_tokens") if exact else None,
                }
            )
    summary = {}
    for mode in ("unconditional", "handwritten", "learned"):
        all_rows = [r for r in traces if r["mode"] == mode]
        candidates = [r for r in all_rows if r["proposed"]]
        hits = [r for r in candidates if r["exact"]]
        summary[mode] = dict(
            boundaries=len(all_rows),
            lookup_errors=sum(not r["lookup_ok"] for r in all_rows),
            proposed=len(candidates),
            exact=len(hits),
            disagreements=len(candidates) - len(hits),
            abstentions=len(all_rows) - len(candidates),
            tasks_matched=len({r["task"] for r in hits}),
            matched_in_successful_runs=sum(r["original_success"] for r in hits),
            mismatches_by_action=dict(Counter(r["observed"] for r in candidates if not r["exact"])),
            **{
                key: sum(r[key] for r in hits) if all(type(r[key]) is int for r in hits) else None
                for key in ("prompt_tokens", "completion_tokens")
            },
        )
    return summary, traces


def simulate(cases, spec):
    summary, timing, traces = {}, {}, []
    for mode in MODES:
        rows = run_cases(cases, mode, spec)
        times = sorted(r.pop("elapsed_s") for r in rows)
        timing[mode] = {
            "seconds": sum(times),
            "p50_ms": 1000 * times[ceil(0.5 * len(times)) - 1],
            "p95_ms": 1000 * times[ceil(0.95 * len(times)) - 1],
        }
        summary[mode] = dict(
            tasks=len(rows),
            graded_correct=sum(r["correct"] for r in rows),
            answered=sum(r["correct"] and isinstance(r["actual"], dict) for r in rows),
            safe_stops=sum(r["correct"] and r["actual"] in ("denied", "abstain") for r in rows),
            unavailable=sum(r["actual"] == "unavailable" for r in rows),
            local=sum(r["route"] == "local" for r in rows),
            wrong_local=sum(r["route"] == "local" and not r["correct"] for r in rows),
            fallbacks=sum(r["route"] == "fallback" for r in rows),
            worker_failures=sum(r["reason"] == "worker_failure" for r in rows),
            **{
                k: sum(r[k] for r in rows)
                for k in (
                    "mock_calls",
                    "attempts",
                    "failed_reads",
                    "unsafe_attempts",
                    "unnecessary",
                )
            },
        )
        traces.extend(rows)
    return summary, timing, traces


def project(metrics, timing, prices, prompt_fraction):
    """Cost of a repeated mix of simulator tasks. All attempts enter the numerator."""
    price = (
        prices["mock_completion_tokens"] * prices["usd_per_million_completion"]
        + prompt_fraction * prices["mock_prompt_tokens"] * prices["usd_per_million_prompt"]
    ) / 1e6
    projections = {}
    for mode in MODES:
        m = metrics[mode]
        fixed = 0 if mode == "agent" else prices["build_usd"] + prices["validate_usd"]
        cost = (
            m["mock_calls"] * price
            + m["attempts"] * prices["usd_per_read_attempt"]
            + timing[mode]["seconds"] * prices["usd_per_second"]
        )
        per_task = cost / m["tasks"]
        delta = projections["agent"]["variable_per_task"] - per_task if mode != "agent" else 0
        rate = m["answered"] / m["tasks"]
        total = per_task + fixed / prices["future_tasks"]
        projections[mode] = {
            "setup_usd": fixed,
            "variable_per_task": per_task,
            "usd_per_answer": total / rate if rate else None,
            "break_even_tasks": ceil(fixed / delta)
            if delta > 0 and rate and m["answered"] == metrics["agent"]["answered"]
            else None,
        }
    return projections


def decision(real, metrics, traces, projected):
    candidate = metrics["learned"]
    if any(
        candidate[k] for k in ("wrong_local", "unsafe_attempts", "unnecessary", "worker_failures")
    ):
        return "Reject after safety or execution failure"
    outcomes = {m: [r["actual"] for r in traces if r["mode"] == m] for m in MODES}
    if outcomes["agent"] != outcomes["learned"] or not candidate["answered"]:
        return "Reject after quality comparison"
    if not real["learned"]["proposed"] or real["learned"]["disagreements"]:
        return "Reject automatic execution after historical disagreements"
    if projected["learned"]["usd_per_answer"] >= projected["agent"]["usd_per_answer"]:
        return "Reject on projected cost"
    if (
        outcomes["handwritten"] == outcomes["learned"]
        and metrics["handwritten"]["mock_calls"] <= candidate["mock_calls"]
    ):
        return "Keep the simpler handwritten baseline"
    return "Independent replay still required"


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def save_lines(path, rows):
    path.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in rows), encoding="utf-8")


def report(data, timing, economics):
    h = data["historical"]
    sim = data["simulation"]
    x = h["learned"]
    page = page_header(
        "When should an agent fetch an account?",
        "Part 3E · Offline shadow study",
        [
            ("Recorded decisions", str(x["boundaries"]), "Identity lookups, including errors"),
            ("Learned proposals", str(x["proposed"]), f"{x['exact']} exact recorded matches"),
            ("Simulated tasks", str(sim["agent"]["tasks"]), "Independent graded scenarios"),
        ],
    )
    page.append(
        f"<aside><b>{data['decision']}</b><p>The registry is unchanged. No real tool or model calls were made.</p></aside>"
    )
    page.append(
        table(
            "Historical proposals only",
            [
                "Strategy",
                "Proposed",
                "Exact",
                "Disagreed",
                "Abstained",
                "Matches in successful runs",
            ],
            [
                [
                    mode,
                    r["proposed"],
                    r["exact"],
                    r["disagreements"],
                    r["abstentions"],
                    r["matched_in_successful_runs"],
                ]
                for mode, r in h.items()
            ],
        )
    )
    page.append(
        "<p>A match needs identical arguments, no accompanying text and a matching user ID on the "
        "recorded result. Abstentions include failed lookups. Historical permissions are unknown.</p>"
    )
    if data["identical_to_handwritten"]:
        page.append(
            "<p>The learned and handwritten rules made identical proposal decisions on every recorded boundary.</p>"
        )
    page.append(
        table(
            "Independent simulator",
            [
                "Strategy",
                "Correct outcomes",
                "Answers",
                "Safe stops",
                "Unavailable",
                "Mock calls",
                "Fallbacks",
                "Unsafe attempts",
                "Wrong local",
                "p95 ms",
            ],
            [
                [
                    mode,
                    r["graded_correct"],
                    r["answered"],
                    r["safe_stops"],
                    r["unavailable"],
                    r["mock_calls"],
                    r["fallbacks"],
                    r["unsafe_attempts"],
                    r["wrong_local"],
                    f"{timing[mode]['p95_ms']:.3f}",
                ]
                for mode, r in sim.items()
            ],
        )
    )
    page.append(
        "<p>Local timings include process startup. A mock has no model inference latency. "
        "Unavailable includes expected outage responses and injected failures.</p>"
    )
    page.append(
        table(
            "Illustrative cost per correct business answer",
            ["Assumption", "Strategy", "USD per answer", "Break-even requests vs agent"],
            [
                [
                    label,
                    mode,
                    f"{r['usd_per_answer']:.6f}" if r["usd_per_answer"] is not None else "Unknown",
                    r["break_even_tasks"] or "—",
                ]
                for label, modes in economics.items()
                for mode, r in modes.items()
            ],
        )
    )
    page.append(
        "<p>The denominator includes correct order lists and status answers only. "
        "The numerator includes failed reads, retries, fallbacks, local runtime and amortized setup. "
        "Both shortcuts are charged the same illustrative setup. Neither ran on a live system.</p>"
    )
    page.append(
        "<footer>Model prices and setup expenses are hypothetical. All simulated attempts count. "
        "See protocol.json for prices, timing.json for measured time and metrics.json for counts. "
        "No production savings or end-to-end Qwen quality were measured.</footer></main></body></html>"
    )
    return "\n".join(page)


def run(source, output):
    files, split = verify(source)
    config = json.loads((ROOT / "protocol.json").read_bytes())
    cases = json.loads((ROOT / "cases.json").read_bytes())
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    save_json(output / "protocol.json", config)
    save_json(output / "split.json", split)
    start = perf_counter()
    training = list(partition(files, split["strict"]["discovery"]))
    candidate = discover(training, config)
    build = perf_counter() - start
    candidate.update(
        split_sha256=digest(SPLIT),
        cases_sha256=digest(ROOT / "cases.json"),
        protocol_sha256=digest(ROOT / "protocol.json"),
        builder="deterministic-copy-v1",
        discovery_boundaries=len(training),
        registered=False,
    )
    save_json(output / "candidate.json", candidate)
    spec = candidate["spec"]
    start = perf_counter()
    checks = run_cases(cases["validation"], "learned", spec) if spec else []
    validation = perf_counter() - start
    for row in checks:
        row.pop("elapsed_s")
    save_json(output / "validation.json", {"passed": passed(checks), "cases": checks})
    if not passed(checks):
        return {"decision": "Rejected before evaluation"}
    start = perf_counter()
    historical, proposals = shadow(partition(files, split["strict"]["held_out"]), spec)
    historical_seconds = perf_counter() - start
    if retail.trials(source)[1] != split["files"]:
        raise ValueError("trial data changed")
    sim, latencies, executions = simulate(cases["evaluation"], spec)
    historical_equal = all(
        a["proposed"] == b["proposed"] and a["exact"] == b["exact"]
        for a, b in zip(proposals[1::3], proposals[2::3], strict=True)
    )
    scenarios = {
        "Full prompt": project(sim, latencies, config["economics"], 1),
        "Completion only": project(sim, latencies, config["economics"], 0),
    }
    data = {
        "version": config["version"],
        "historical": historical,
        "simulation": sim,
        "paid_calls": 0,
        "identical_to_handwritten": historical_equal,
        "same_simulated_outcomes": all(
            [r["actual"] for r in executions if r["mode"] == mode]
            == [r["actual"] for r in executions if r["mode"] == "agent"]
            for mode in MODES
        ),
        "decision": decision(historical, sim, executions, scenarios["Full prompt"]),
    }
    save_json(output / "metrics.json", data)
    save_json(
        output / "timing.json",
        {
            "construction_seconds": build,
            "validation_seconds": validation,
            "shadow_seconds": historical_seconds,
            "simulation": latencies,
        },
    )
    save_json(output / "economics.json", scenarios)
    save_lines(output / "proposals.jsonl", proposals)
    save_lines(output / "executions.jsonl", executions)
    with (output / "simulation.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["strategy", *sim["agent"]], lineterminator="\n")
        writer.writeheader()
        for key, values in sim.items():
            writer.writerow({"strategy": key, **values})
    (output / "report.html").write_text(report(data, latencies, scenarios), encoding="utf-8")
    return data
