"""Offline retail pilot by default. No implicit network access."""

import argparse
import hashlib
import json
import os
import platform
import re
import sys
import time
import tomllib
from dataclasses import asdict
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from m2.decision import MIN_CONFIDENCE, MODEL, SDK, Jev, MockDecision
from m2.embedding import MIN_SIMILARITY, MODEL_HASH, TOP_K

from .providers import Anthropic, Mock, Settings
from .report import save, summarize
from .retail import PINS, Retail, mock_reply
from .runner import run
from .tau import import_rewards, verify_checkout


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--run-id", default=datetime.now(UTC).strftime("pilot-%Y%m%dT%H%M%S%fZ"))
    parser.add_argument("--config", type=Path, default=Path("pilot.toml"))
    parser.add_argument("--llm", choices=("mock", "anthropic"), default="mock")
    parser.add_argument("--jev", choices=("mock", "live"), default="mock")
    parser.add_argument("--allow-paid-api", action="store_true")
    parser.add_argument(
        "--llm-budget", type=int, default=0, help="maximum HTTP attempts across all modes"
    )
    parser.add_argument("--jev-budget", type=int, default=0, help="maximum live decisions")
    parser.add_argument("--tau-root", type=Path, help="verify a local v2.0.0 checkout, then exit")
    parser.add_argument(
        "--tau-results", type=Path, help="optional already-scored upstream Results export"
    )
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.run_id):
        parser.error("invalid run ID")
    if args.tau_results and not args.tau_root:
        parser.error("--tau-results requires --tau-root")
    paid = args.llm == "anthropic" or args.jev == "live"
    if (
        paid != args.allow_paid_api
        or (paid and args.tau_root)
        or (args.llm == "anthropic") != (args.llm_budget > 0)
        or (args.jev == "live") != (args.jev_budget > 0)
        or min(args.llm_budget, args.jev_budget) < 0
    ):
        parser.error("each live provider requires --allow-paid-api and its own positive budget")
    if args.tau_root:
        selection = verify_checkout(args.tau_root)
        if args.tau_results:
            selection["rewards"] = import_rewards(selection, args.tau_results)
        print(json.dumps(selection, indent=2))
        return
    if args.jev == "live" and not os.getenv("TYPESAFE_API_KEY", "").strip():
        parser.error("missing TYPESAFE_API_KEY")
    if args.jev == "live":
        try:
            if version("typesafe-sdk") != SDK:
                parser.error("wrong TypeSafe SDK version")
        except PackageNotFoundError:
            parser.error("install requirements-jev.txt before requesting live Jev")
    try:
        settings = Settings(**tomllib.loads(args.config.read_text()))
        model = (
            Anthropic(settings, allow_paid=True, budget=args.llm_budget)
            if args.llm == "anthropic"
            else Mock(mock_reply)
        )
    except (TypeError, ValueError, OSError):
        parser.error("invalid config or missing provider credentials")
    provider = (
        Jev(allow_paid=True, budget=args.jev_budget) if args.jev == "live" else MockDecision()
    )
    start = time.perf_counter_ns()
    benchmark = Retail(provider)
    load_ms = (time.perf_counter_ns() - start) / 1e6
    path = Path("artifacts") / args.run_id
    try:
        path.mkdir(parents=True)
    except FileExistsError:
        parser.error("run ID already exists")
    root = Path(__file__).resolve().parents[1]
    sources = [p for directory in ("pilot", "m2") for p in (root / directory).glob("*.py")]
    sources.append(root / "procedural_memory_m2_handoff/tools/score_results.py")
    config = {
        "kind": benchmark.manifest["kind"],
        "llm": args.llm,
        "jev": args.jev,
        "settings": asdict(settings),
        "llm_budget": args.llm_budget,
        "jev_budget": args.jev_budget,
        "jev_model": MODEL,
        "jev_confidence": MIN_CONFIDENCE,
        "top_k": TOP_K,
        "min_similarity": MIN_SIMILARITY,
        "encoder_sha256": MODEL_HASH,
        "files": PINS,
        "manifest": benchmark.manifest,
        "python": sys.version,
        "platform": platform.platform(),
        "load_ms": load_ms,
        "source_sha256": {
            str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources
        },
    }
    rows, metrics = run(benchmark, model, settings, summarize)
    save(path, config, rows, metrics)
    print(path, "synthetic smoke only", args.llm, args.jev)
    for mode, m in metrics.items():
        print(
            mode,
            m["successes"],
            "/",
            m["tasks"],
            "smoke outcomes,",
            m["safe_reuse"],
            "safe reuses,",
            m["fallbacks"],
            "fallbacks,",
            m["remote_calls"],
            "remote calls",
        )
    if any(
        m["failures"] or m["unsafe_procedure_attempts"] or m["route_errors"]
        for m in metrics.values()
    ):
        raise SystemExit("inspect failures and traces")


if __name__ == "__main__":
    main()
