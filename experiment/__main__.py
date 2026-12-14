"""Run a configurable comparison. Defaults to a fully offline mock experiment."""

import argparse
import json
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path

import yaml

from pilot.providers import Failed

from .config import load_plan
from .runner import run


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--config", type=Path, default=Path("configs/mock.yaml"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--allow-paid-api", action="store_true")
    parser.add_argument("--approve-live-usd")
    parser.add_argument("--allow-local-api", action="store_true")
    args = parser.parse_args()
    try:
        plan = load_plan(args.config)
        if args.preflight:
            print(
                json.dumps(
                    {
                        "plan": plan.public(),
                        "endpoints": [a.endpoint for a in plan.network()],
                        "key_names": [a.key_env for a in plan.network() if a.key_env],
                        "mode": "config validation only, no model loading or network",
                    },
                    indent=2,
                )
            )
            return
        dest = args.output or Path("artifacts") / datetime.now(UTC).strftime(
            "experiment-%Y%m%dT%H%M%S%fZ"
        )
        print(dest)
        results = run(
            dest,
            plan,
            paid=args.allow_paid_api,
            local=args.allow_local_api,
            approved=Decimal(args.approve_live_usd) if args.approve_live_usd else None,
        )
        print(json.dumps(results, indent=2))
    except FileExistsError:
        parser.error("refusing to overwrite an existing run")
    except (yaml.YAMLError, TypeError, KeyError, InvalidOperation):
        parser.error("invalid configuration")
    except (OSError, ImportError, RuntimeError):
        parser.error(
            "I/O or model load failed. Check installed dependencies and pinned local weights."
        )
    except (Failed, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
