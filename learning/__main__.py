"""Build and verify one version of a read-only generated procedure."""

import argparse
import json
from pathlib import Path

from m2.retail import Denied
from pilot.providers import Failed

from .builder import Mock, Opus
from .pipeline import DEFAULT, LIVE, SAVED, build, read, register, reuse, validate


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "stage", choices=["build", "inspect", "validate", "register", "reuse", "demo"]
    )
    parser.add_argument("--path", type=Path)
    parser.add_argument("--trace", type=Path, default=SAVED)
    parser.add_argument("--task", default="25")
    parser.add_argument("--turn", type=int, default=2)
    parser.add_argument("--builder", choices=["mock", "opus"], default="mock")
    parser.add_argument("--allow-paid-api", action="store_true")
    parser.add_argument("--approve-live-usd", choices=["0.05"])
    args = parser.parse_args()
    live = args.builder == "opus"
    if (
        live != args.allow_paid_api
        or live != bool(args.approve_live_usd)
        or (
            live
            and (
                args.stage != "build"
                or args.path
                or args.trace != SAVED
                or args.task != "25"
                or args.turn != 2
            )
        )
    ):
        parser.error("Opus requires build with the pinned source and both paid flags")
    path = args.path or (LIVE if live else DEFAULT / "v1")
    print(path)
    try:
        if args.stage in ("build", "demo"):
            build(path, Opus(approved=True) if live else Mock(), args.trace, args.task, args.turn)
        if args.stage == "inspect":
            print(json.dumps(read(path / "provenance.json"), indent=2))
        if args.stage in ("validate", "demo"):
            report = validate(path)
            print("Validation passed", len(report["results"]))
        if args.stage in ("register", "demo"):
            print("Registered", register(path))
        if args.stage in ("reuse", "demo"):
            print(json.dumps(reuse(path), indent=2))
    except FileExistsError:
        parser.error("artifact exists, refusing to overwrite or retry")
    except (
        OSError,
        ValueError,
        KeyError,
        IndexError,
        TypeError,
        StopIteration,
        Denied,
        Failed,
    ) as error:
        parser.error(f"stopped ({type(error).__name__}), inspect saved evidence")


if __name__ == "__main__":
    main()
