#!/usr/bin/env python3
"""Score procedural-memory *router* traces; not the official τ-bench evaluator.

Only the Python standard library is used. Unknown cost or success metrics remain
unknown, rather than being treated as zero. Input rows follow trace.schema.json.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


def wilson_interval(k: int, n: int, z: float = 1.96):
    if n == 0:
        return None
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    delta = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [max(0, center - delta), min(1, center + delta)]


def percentile(values, q):
    if not values:
        return None
    s = sorted(values)
    x = (len(s) - 1) * q
    lo, hi = int(math.floor(x)), int(math.ceil(x))
    return s[lo] + (s[hi] - s[lo]) * (x - lo)


def score_group(rows):
    n = len(rows)
    ids = [row.get("case_id") for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate case_id within variant; separate repeated trials")
    for row in rows:
        if not isinstance(row["eligible"], bool):
            raise ValueError("eligible must be boolean")
        if not row["eligible"] and row["expected_procedure_id"] is not None:
            raise ValueError("ineligible cases must have null expected_procedure_id")
        if row["eligible"] and not row["expected_procedure_id"]:
            raise ValueError("eligible cases must name an expected procedure")
        if row["execution_attempted"] and not row["predicted_procedure_id"]:
            raise ValueError("an execution attempt needs a predicted procedure")
        if row["execution_success"] and not row["execution_attempted"]:
            raise ValueError("execution cannot succeed without an attempt")

    eligible = sum(bool(r["eligible"]) for r in rows)
    attempted = sum(bool(r["execution_attempted"]) for r in rows)

    def safe_hit(row):
        return bool(row["execution_attempted"] and row["eligible"]
                    and row["predicted_procedure_id"] == row["expected_procedure_id"]
                    and row["validation_passed"] and row["execution_success"])

    safe = sum(safe_hit(r) for r in rows)
    bad_attempts = sum(bool(r["execution_attempted"] and (
        not r["eligible"] or
        r["predicted_procedure_id"] != r["expected_procedure_id"] or
        not r["validation_passed"]
    )) for r in rows)
    incorrect_executed = sum(bool(r["execution_attempted"] and (
        not r["eligible"] or r["predicted_procedure_id"] != r["expected_procedure_id"]
    )) for r in rows)
    latency = [r["route_latency_ms"] for r in rows if r.get("route_latency_ms") is not None]
    costs = [r["cost_usd"] for r in rows if r.get("cost_usd") is not None]
    task_successes = [r["task_success"] for r in rows if r.get("task_success") is not None]
    modes = sorted(set(r.get("provider_mode", "unknown") for r in rows))

    return {
        "n": n, "eligible_n": eligible, "attempted_n": attempted,
        "safe_reused_n": safe,
        "safe_reuse_rate": safe / n if n else None,
        "safe_reuse_rate_95pct_ci": wilson_interval(safe, n),
        "eligible_coverage": safe / eligible if eligible else None,
        "eligible_coverage_95pct_ci": wilson_interval(safe, eligible),
        "wrong_procedure_executions_n": incorrect_executed,
        "unsafe_execution_attempts_n": bad_attempts,
        "abstained_or_fell_back_eligible_n": sum(bool(r["eligible"] and not safe_hit(r)) for r in rows),
        "task_success_measured_n": len(task_successes),
        "task_success_rate_measured_only": sum(task_successes) / len(task_successes) if task_successes else None,
        "latency_measured_n": len(latency),
        "latency_p50_ms": percentile(latency, 0.50),
        "latency_p95_ms": percentile(latency, 0.95),
        "cost_measured_n": len(costs),
        "total_cost_usd_if_complete": sum(costs) if len(costs) == n else None,
        "provider_modes": modes,
        "warning": ("MOCKED DECISIONS: do not treat as live model evidence" if "mock" in modes else None)
    }


def score(rows):
    by_variant = defaultdict(list)
    for row in rows:
        required = ("case_id", "variant", "eligible", "expected_procedure_id",
                    "predicted_procedure_id", "validation_passed", "execution_attempted",
                    "execution_success", "task_success", "route_latency_ms", "cost_usd")
        missing = [k for k in required if k not in row]
        if missing:
            raise ValueError(f"missing keys in {row.get('case_id')}: {missing}")
        for k in ("validation_passed", "execution_attempted", "execution_success"):
            if not isinstance(row[k], bool):
                raise ValueError(f"{k} must be boolean")
        if row["task_success"] is not None and not isinstance(row["task_success"], bool):
            raise ValueError("task_success must be null or boolean")
        for k in ("route_latency_ms", "cost_usd"):
            if row[k] is not None and (isinstance(row[k], bool) or
                                      not isinstance(row[k], (int, float)) or
                                      not math.isfinite(row[k]) or row[k] < 0):
                raise ValueError(f"{k} must be nonnegative finite number or null")
        by_variant[row["variant"]].append(row)
    return {variant: score_group(group) for variant, group in sorted(by_variant.items())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jsonl", type=Path, help="JSON Lines request traces")
    parser.add_argument("--output", type=Path, help="write metrics.json")
    args = parser.parse_args()
    rows = []
    for lineno, line in enumerate(args.jsonl.read_text(encoding="utf8").splitlines(), 1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise SystemExit(f"line {lineno}: {exc}") from exc
    report = {"kind": "isolated_router_metrics_not_official_tau_bench", "variants": score(rows)}
    content = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(content + "\n", encoding="utf8")
    print(content)


if __name__ == "__main__":
    main()
