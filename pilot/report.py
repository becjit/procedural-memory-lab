"""Portable aggregate metrics and machine-readable artifacts."""

import csv
import json
from pathlib import Path

from procedural_memory_m2_handoff.tools.score_results import percentile, wilson_interval


def complete(values):
    return sum(values) if values and all(v is not None for v in values) else None


def summarize(rows: list[dict]) -> dict:
    reports = {}
    for mode in dict.fromkeys(row["mode"] for row in rows):
        group = [r for r in rows if r["mode"] == mode]
        turns = [t for r in group for t in r["turns"]]
        checks = [c for r in group for c in r["grade"]["checks"]]
        routes = [t["route"] for t in turns if t["route"] is not None]
        calls = [c for t in turns for c in t["calls"]]
        remote = [c for c in calls if c["remote"]]
        jev = [r for r in routes if r["remote_calls"]]
        usage = [c["usage"] for c in remote] + [r["decision"] or {} for r in jev]
        success = sum(r["grade"]["task_success"] for r in group)
        latencies = [r["latency_ms"] for r in group]
        eligible = sum(c["eligible"] for c in checks)
        safe = sum(c["safe_reuse"] for c in checks)
        correct = sum(c["route_correct"] is True for c in checks)
        unsafe = sum(c["unsafe_attempt"] for c in checks)
        blocked = sum(a["denied"] for t in turns for a in t["tools"])
        reports[mode] = {
            "tasks": len(group),
            "turns": len(turns),
            "successes": success,
            "task_success_rate": success / len(group),
            "success_95pct_ci": wilson_interval(success, len(group)),
            "failed_tasks": len(group) - success,
            "failures": sum(t["failure"] is not None for t in turns),
            "routes": len(routes),
            "correct_routes": correct,
            "routing_accuracy": correct / len(routes) if routes else None,
            "eligible": eligible,
            "safe_reuse": safe,
            "safe_reuse_rate": safe / len(turns) if routes else None,
            "eligible_coverage": safe / eligible if routes and eligible else None,
            "unsafe_procedure_attempts": unsafe,
            "blocked_tool_attempts": blocked,
            "unsafe_attempts": unsafe + blocked,
            "fallbacks": sum(t["fallback"] for t in turns),
            "route_errors": sum(
                str(r["error_class"]).startswith("failed_") or r["error_class"] == "timeout"
                for r in routes
            ),
            "llm_calls": len(calls),
            "mock_llm_calls": len(calls) - len(remote),
            "retry_calls": sum(c["attempt"] > 1 for c in calls),
            "model_errors": sum(bool(c["error"]) for c in calls),
            "mock_jev_decisions": sum(
                r["provider_mode"] == "mock" and r["decision"] is not None for r in routes
            ),
            "jev_api_calls": sum(r["remote_calls"] for r in jev),
            "remote_calls": len(remote) + sum(r["remote_calls"] for r in jev),
            "input_tokens": complete([u.get("input_tokens") for u in usage]),
            "output_tokens": complete([u.get("output_tokens") for u in usage]),
            "metered_calls": sum(
                u.get("input_tokens") is not None and u.get("output_tokens") is not None
                for u in usage
            ),
            "api_cost_usd": complete([u.get("cost_usd") for u in usage]),
            "latency_p50_ms": percentile(latencies, 0.5),
            "latency_p95_ms": percentile(latencies, 0.95),
        }
    return reports


def save(directory: Path, config: dict, rows: list[dict], metrics: dict):
    def write(name, data):
        with (directory / name).open("x") as out:
            json.dump(data, out, indent=2, sort_keys=True, allow_nan=False)
            out.write("\n")

    write("config.json", config)
    write("metrics.json", {"kind": config["kind"], "official_score": None, "modes": metrics})
    with (directory / "metrics.csv").open("x", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=["kind", "mode", *next(iter(metrics.values()))])
        writer.writeheader()
        for mode, report in metrics.items():
            writer.writerow({"kind": config["kind"], "mode": mode, **report})
    with (directory / "traces.jsonl").open("x") as out:
        for row in rows:
            out.write(json.dumps(row, allow_nan=False) + "\n")
    write(
        "failures.json",
        [
            {
                "id": r["task_id"],
                "mode": r["mode"],
                "reasons": [
                    t["failure"] or "incorrect_result"
                    for t, c in zip(r["turns"], r["grade"]["checks"], strict=True)
                    if not c["correct"]
                ],
            }
            for r in rows
            if not r["grade"]["task_success"]
        ],
    )
