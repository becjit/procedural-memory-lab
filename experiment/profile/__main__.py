"""Profile exported agent requests locally, without running tools or contacting providers."""

import argparse
from datetime import UTC, datetime
from pathlib import Path

from .adapters import ingest
from .analysis import analyze
from .report import save

DEMO = Path(__file__).with_name("demo.jsonl")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, prog="pm-lab", allow_abbrev=False)
    parser.add_argument(
        "command",
        choices=(
            "demo",
            "inspect",
            "analyze",
            "claude-inventory",
            "freeze-claude",
            "discover-claude",
            "discover-retail",
            "subflows-claude",
            "subflows-retail",
            "customers-retail",
            "shadow-retail",
        ),
    )
    parser.add_argument(
        "source",
        type=Path,
        nargs="?",
        help="JSON, JSONL, flat directory or Claude Code projects directory",
    )
    parser.add_argument("--mapping", type=Path, help="Local YAML field mapping")
    parser.add_argument("--output", type=Path, help="New directory (default under artifacts/)")
    parser.add_argument(
        "--examples", action="store_true", help="Include masked wording examples in local reports"
    )
    parser.add_argument(
        "--metadata-only", action="store_true", help="Discard content and skip text grouping"
    )
    parser.add_argument(
        "--model", choices=("lexical", "bge"), help="Default lexical, BGE requires cached weights"
    )
    parser.add_argument("--threshold", type=float, help="Minimum cosine similarity for grouping")
    parser.add_argument(
        "--min-count",
        type=int,
        default=2,
        help="Minimum requests, or sessions for claude-inventory (default 2)",
    )
    parser.add_argument(
        "--split", type=Path, help="Frozen session manifest for discovery or sub-workflows"
    )
    args = parser.parse_args(argv)
    if args.command in {"freeze-claude", "discover-claude", "discover-retail", "subflows-claude"}:
        if (
            args.mapping
            or args.metadata_only
            or args.examples
            or args.threshold is not None
            or args.min_count != 2
        ):
            parser.error("discovery uses fixed filters and aggregate outputs")
        if (args.command in {"discover-claude", "subflows-claude"}) != bool(args.split):
            parser.error("--split is required for discover-claude and subflows-claude only")
        if (args.command == "discover-retail" and args.source) or (
            args.command != "discover-retail" and not args.source
        ):
            parser.error("provide a source for Claude Code only")
        if args.command == "freeze-claude" and args.model:
            parser.error("freeze uses metadata only")
    elif args.command in {"subflows-retail", "customers-retail", "shadow-retail"}:
        if args.command == "shadow-retail" and args.split:
            parser.error("shadow-retail uses the frozen customer partition")
        if not args.source or any(
            (
                args.mapping,
                args.metadata_only,
                args.examples,
                args.model,
                args.threshold is not None,
                args.min_count != 2,
            )
        ):
            parser.error("provide a local trial directory, optionally --split and --output")
    elif args.split:
        parser.error("--split requires a discovery or retail study command")
    if args.command == "demo":
        if args.source or args.mapping:
            parser.error("demo uses the bundled synthetic data")
        args.source = DEMO
    elif not args.source and args.command != "discover-retail":
        parser.error("provide an export file or directory")
    if (args.metadata_only or args.command in ("inspect", "claude-inventory")) and (
        args.model or args.threshold is not None or args.examples
    ):
        parser.error("text grouping requires analyze or demo without --metadata-only")
    if args.min_count < 2 or (args.threshold is not None and not 0 < args.threshold <= 1):
        parser.error("use --min-count >= 2 and a threshold in (0, 1]")
    output = args.output or Path("artifacts") / datetime.now(UTC).strftime(
        "profile-%Y%m%dT%H%M%S%fZ"
    )
    try:
        if output.exists():
            parser.error("refusing to overwrite an existing output directory")
        if args.command == "freeze-claude":
            from .split import freeze

            print(freeze(args.source, output))
            print(output / "split.json")
            return
        if args.command == "shadow-retail":
            from experiment.shadow.study import run

            print(run(args.source, output)["decision"])
            print(output)
            return
        if args.command == "customers-retail":
            from . import retail_customers

            data = retail_customers.run(args.source, output, args.split)
            for key, group in data["groups"].items():
                item = group["identity"]
                print(retail_customers.LABELS[key], item["exact"], "of", item["proposed"])
            print(f"Open {output / 'report.html'}")
            return
        if args.command == "subflows-retail":
            from . import retail_study

            data = retail_study.run(args.source, output, args.split)
            stats = data["held_out"]
            print("Held-out next actions", stats["scored"], "Correct", stats["correct"])
            print(f"Open {output / 'report.html'}")
            return
        if args.command == "subflows-claude":
            from . import subflows

            data = subflows.run(args.source, args.split, args.model or "lexical", output)
            for label, stats in data["scope"].items():
                print(label, stats["responses"])
            print(f"Open {output / 'report.html'}")
            return
        if args.command.startswith("discover-"):
            from .discovery import run

            data = run(args.source, args.split, args.model or "lexical", output)
            for label, stats in data["stages"].items():
                print(label, stats["requests"])
            print(f"Open {output / 'report.html'}")
            return
        if args.command == "claude-inventory":
            from .claude import inventory, save_inventory

            if args.mapping:
                parser.error("claude-inventory accepts only native Claude Code JSONL")
            print(save_inventory(inventory(args.source, args.min_count), output))
            print(f"Open {output / 'report.html'}")
            return
        records, manifest = ingest(args.source, args.mapping, args.metadata_only)
        manifest["demo"] = args.command == "demo"
        profile = analyze(
            records,
            manifest,
            inspect=args.command == "inspect",
            model=args.model or "lexical",
            threshold=args.threshold,
            minimum=args.min_count,
            examples=args.examples,
        )
        print(save(profile, output))
        print(f"Open {output / 'report.html'}")
    except FileExistsError:
        parser.error("refusing to overwrite existing output")
    except (ImportError, OSError, RuntimeError):
        parser.error("check local paths, mapping dependency and cached model files")
    except (ValueError, TypeError, AttributeError, KeyError, OverflowError, RecursionError):
        parser.error("invalid, unsupported or conflicting records. Check JSON, IDs and mapping.")


if __name__ == "__main__":
    main()
