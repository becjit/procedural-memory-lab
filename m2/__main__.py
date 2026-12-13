"""Simulated retail routing. Only frozen synthetic requests are accepted."""

import argparse
import json
import platform
import re
import resource
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from procedural_memory_m2_handoff.tools import score_results

from .decision import HTTP_TIMEOUT, MIN_CONFIDENCE, MODEL, SDK, Jev, MockDecision
from .embedding import MIN_SIMILARITY, MODEL_HASH, TOP_K, CPUEncoder, Index
from .evaluation import digest, evaluate, fixtures, summarize
from .retail import CONTRACTS, POLICY, REGISTRY, RELEASE, TIMEOUT
from .router import Router, timed


def write(path: Path, value) -> None:
    with path.open("x") as out:
        json.dump(value, out, indent=2, sort_keys=True, allow_nan=False)
        out.write("\n")


def main() -> None:
    start = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--split", choices=("dev", "audit"), default="dev")
    parser.add_argument("--run-id", default=datetime.now(UTC).strftime("m2-%Y%m%dT%H%M%S%fZ"))
    parser.add_argument("--live-jev-smoke", action="store_true", help="one synthetic dev request")
    parser.add_argument(
        "--allow-paid-api", action="store_true", help="requires explicit live smoke mode"
    )
    args = parser.parse_args()
    if args.live_jev_smoke != args.allow_paid_api or args.live_jev_smoke and args.split != "dev":
        parser.error("live smoke requires dev and both explicit flags")
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", args.run_id):
        parser.error("invalid run ID")
    manifest, requests, gold = fixtures(args.split)
    directory = Path("artifacts") / args.run_id
    try:
        directory.mkdir(parents=True)
    except FileExistsError:
        parser.error("choose an unused run ID")
    startup = {}
    with timed(startup, "load_weights"):
        encoder = CPUEncoder()
    with timed(startup, "index"):
        index = Index(encoder, {k: v.description for k, v in REGISTRY.items()})
    with timed(startup, "warmup"):
        index.search("check the current order status")
    arms = [Router(), Router(full_rules=True), Router(index), Router(index, MockDecision())]
    if args.live_jev_smoke:
        arms = [Router(index, Jev(allow_paid=True, budget=1))]
        requests = requests[:1]
    files = sorted(Path(__file__).parent.glob("*.py")) + [Path(score_results.__file__)]
    config = {
        "release": RELEASE,
        "policy": POLICY,
        "split": args.split,
        "embedding": "retail-contrastive-v1",
        "model_sha256": MODEL_HASH,
        "top_k": TOP_K,
        "min_similarity": MIN_SIMILARITY,
        "jev_model": MODEL,
        "sdk_pin": SDK,
        "min_confidence": MIN_CONFIDENCE,
        "jev_call_budget": int(args.live_jev_smoke),
        "http_timeout_s": HTTP_TIMEOUT,
        "worker_timeout_s": TIMEOUT,
        "variants": [a.variant for a in arms],
        "source_sha256": {p.name: digest(p) for p in files},
        "threads": 1,
        "concurrency": 1,
        "warmup_queries": 1,
        "training_seed": 7331,
    }
    write(directory / "config.json", config)
    write(directory / "dataset_manifest.json", manifest)
    write(directory / "registry.json", [p.metadata() for p in REGISTRY.values()])
    write(directory / "contracts.json", CONTRACTS)
    setup_ms = 1000 * (time.perf_counter() - start)
    rows = []
    resources = {}
    with (directory / "traces.jsonl").open("x") as output:
        for arm in arms:
            cpu = time.process_time()
            child = resource.getrusage(resource.RUSAGE_CHILDREN)
            wall = time.perf_counter()
            traces = evaluate(arm, requests, gold)
            wall = time.perf_counter() - wall
            after = resource.getrusage(resource.RUSAGE_CHILDREN)
            cpu = (
                time.process_time()
                - cpu
                + after.ru_utime
                + after.ru_stime
                - child.ru_utime
                - child.ru_stime
            )
            resources[arm.variant] = {
                "wall_ms": wall * 1000,
                "cpu_ms": cpu * 1000,
                "cpu_percent": 100 * cpu / wall,
            }
            for trace in traces:
                output.write(json.dumps(trace, allow_nan=False) + "\n")
            rows.extend(traces)
    report = summarize(rows)
    write(directory / "metrics.json", report)
    scale = 1 if sys.platform == "darwin" else 1024
    write(
        directory / "environment.json",
        {
            "python": sys.version,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "startup_ms": startup,
            "main_to_ready_ms": setup_ms,
            "parent_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale,
            "worker_peak_rss_bytes": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * scale,
            "resources": resources,
        },
    )
    print(directory)
    for name, result in report["variants"].items():
        print(
            name,
            result["safe_reused_n"],
            "/",
            result["eligible_n"],
            "eligible,",
            result["unsafe_execution_attempts_n"],
            "unsafe attempts",
            result["warning"] or "",
        )
    if args.live_jev_smoke and rows[0]["decision"] is None:
        raise SystemExit("Jev smoke failed closed. Inspect sanitized trace.")


if __name__ == "__main__":
    main()
