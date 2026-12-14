"""Run the frozen Part 2 benchmark or inspect a single request. No paid transport."""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from learning.pipeline import active

from .benchmark import VERSION, example, run
from .data import load
from .encoders import BGEEncoder, Lexical
from .retrieval import Search, calibrate


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--model", choices=["bge", "lexical"], default="bge")
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--usd-per-hour", type=float, default=0)
    parser.add_argument("--request", help="Probe the two M4 example orders instead of benchmarking")
    args = parser.parse_args()
    if args.model == "lexical" and args.device != "cpu":
        parser.error("lexical test backend requires CPU")
    if args.request and args.output:
        parser.error("use --output only for benchmark runs")
    try:
        model = BGEEncoder(args.device) if args.model == "bge" else Lexical()
    except (ImportError, OSError) as error:
        parser.error(f"Model unavailable. See docs/SEMANTIC.md ({type(error).__name__})")
    if args.request:
        artifact = active(VERSION)[0]
        search = Search(model, artifact[0]["description"])
        result = example(artifact, search, calibrate(search, load("development")), args.request)
    else:
        path = args.output or Path("artifacts") / datetime.now(UTC).strftime(
            "semantic-%Y%m%dT%H%M%S%fZ"
        )
        print(path)
        try:
            result = run(path, model, args.usd_per_hour)["summary"]
        except (FileExistsError, ValueError) as error:
            parser.error(str(error))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
