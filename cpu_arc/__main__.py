"""Run the fixed test set locally. No model calls unless explicitly enabled."""

import argparse
import hashlib
import json
import os
import platform
import re
import resource
import sys
import time
import tomllib
from collections import Counter
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from .cache import Solver, exact_cache, procedure
from .dataset import Case, development, frozen
from .metrics import Record, metrics
from .provider import source, stub


def write_json(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, sort_keys=True, indent=2) + "\n")


def environment() -> dict:
    package = Path(__file__).parent
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "logical_cpus": os.cpu_count(),
        "clock": time.get_clock_info("perf_counter").implementation,
        "source_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in package.glob("*.py")
        },
    }


def measure(solver: Solver, cases: list[Case], repeats: int) -> tuple[list[Record], dict]:
    rows: list[Record] = []
    cpu = time.process_time_ns()
    wall = time.perf_counter_ns()
    for rep in range(repeats):
        for i, case in enumerate(cases):
            start = time.perf_counter_ns()
            p = solver(case.request)
            elapsed = time.perf_counter_ns() - start
            if rep == 0:
                rows.append(Record(case, p, []))
            else:
                first = rows[i].prediction
                if (p.status, p.output, p.predicted_family, p.arguments, p.rule) != (
                    first.status,
                    first.output,
                    first.predicted_family,
                    first.arguments,
                    first.rule,
                ):
                    raise RuntimeError(f"non-deterministic result for {case.id}")
            rows[i].samples.append({"end_to_end": elapsed, **p.stages_ns})
    wall = time.perf_counter_ns() - wall
    cpu = time.process_time_ns() - cpu
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rows, {
        "passes": repeats,
        "wall_ns": wall,
        "cpu_ns": cpu,
        "cpu_percent_one_core": 100 * cpu / wall,
        "process_peak_rss_bytes": rss if sys.platform == "darwin" else rss * 1024,
    }


def report(directory: Path, arms: dict[str, Solver], cases: list[Case], repeats: int) -> None:
    scores = {}
    failures = [
        "# Incorrect answers, false hits and missed positives",
        "",
        "Each line gives the request, expected result and trace. Null gold means abstain.",
        "",
    ]
    with (directory / "predictions.jsonl").open("w") as out:
        for name, solver in arms.items():
            if solver is stub:
                print(f"{name}  skipped (paid API disabled)")
                scores[name] = {"status": "skipped_stub", "reason": "paid API disabled"}
                continue
            cache = name != "A_source"
            rows, usage = measure(solver, cases, repeats if cache else 1)
            scores[name] = {**metrics(rows, cache=cache), "resources": usage}
            failed = []
            for r in rows:
                trace = {
                    "variant": name,
                    **asdict(r.case),
                    **asdict(r.prediction),
                    "correct": r.correct,
                }
                if not r.correct:
                    failed.append(json.dumps(trace))
                out.write(json.dumps({**trace, "samples_ns": r.samples}) + "\n")
            reasons = Counter(
                (r.case.perturbation, r.prediction.status) for r in rows if not r.correct
            )
            failures.extend([f"## {name} ({len(failed)} errors in {len(rows)} cases)", ""])
            for (kind, status), count in sorted(reasons.items()):
                failures.append(f"- {count} {kind} cases returned `{status}`")
            if failed:
                failures.extend(
                    [
                        "",
                        "<details><summary>Counterexamples</summary>",
                        "",
                        "```jsonl",
                        *failed,
                        "```",
                        "",
                        "</details>",
                        "",
                    ]
                )
            overall = scores[name]["overall"]
            timing = overall["latency_ns"]["end_to_end"]
            print(
                f"{name}  {overall['correct']}/{len(rows)} correct including abstentions  "
                f"p50 {timing['p50']} ns  p95 {timing['p95']} ns"
            )
    write_json(directory / "metrics.json", scores)
    (directory / "failure_analysis.md").write_text("\n".join(failures))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--run-id", default=datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ"))
    parser.add_argument("--repeats", type=int, default=30, help="passes for each offline arm")
    parser.add_argument("--config", type=Path, default=Path("experiment.toml"))
    parser.add_argument(
        "--allow-paid-api",
        action="store_true",
        help="BILLABLE: send each test request once to Anthropic",
    )
    args = parser.parse_args()
    if (
        not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.run_id)
        or not 1 <= args.repeats <= 1000
    ):
        parser.error("choose a simple run ID and 1..1000 repeats")
    try:
        model = tomllib.loads(args.config.read_text())["source_model"]
        if not isinstance(model, str) or not re.fullmatch(r"claude-[a-z0-9.-]+", model):
            parser.error("expected a Claude model ID")
        cases, manifest = frozen()
        baseline = source(model, allow_paid_api=args.allow_paid_api)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))

    exact = exact_cache({c.request: c.gold for c in development() if c.gold is not None})
    directory = Path("artifacts") / args.run_id
    try:
        directory.mkdir(parents=True)
    except FileExistsError:
        parser.error("run directory already exists, choose a fresh --run-id")
    write_json(directory / "dataset_manifest.json", manifest)
    write_json(directory / "environment.json", environment())
    write_json(
        directory / "config.json",
        {
            "run_id": args.run_id,
            "utc": datetime.now(UTC).isoformat(),
            "repeats": args.repeats,
            "source_model": model,
            "allow_paid_api": args.allow_paid_api,
            "exact_seed": "dev positives only",
            "fallback": "abstain",
            "order": "frozen",
        },
    )
    (directory / "experiment.toml").write_text(f'source_model = "{model}"\n')
    command = f"python3.11 -m cpu_arc --repeats {args.repeats} --config {directory}/experiment.toml"
    if args.allow_paid_api:
        command += " --allow-paid-api"
    (directory / "README.md").write_text(f"""# Reproduce from the repository root

{"**Billable** once per test case. Requires ANTHROPIC_API_KEY." if args.allow_paid_api else "Offline CPU run. Arm A is skipped."}
Use the source hashes and Python version in environment.json. A fresh run ID is automatic.

```sh
python3.11 -m cpu_arc.dataset
python3.11 -m pytest -q
{command}
```

See the project README for dependency pins and metric definitions.
Timings and resource use vary. The {len(cases)} cases share templates.
Repeats measure noise and do not increase the number of scored questions.
""")
    report(
        directory,
        {"B_exact": exact, "C_procedure": procedure, "A_source": baseline},
        cases,
        args.repeats,
    )
    print(directory)


if __name__ == "__main__":
    main()
