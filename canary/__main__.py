"""A single two-task Anthropic canary. Preflight and rehearsal are offline."""

import argparse
import hashlib
import json
import platform
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter_ns

from pilot.contracts import digest
from pilot.providers import Failed
from pilot.report import save, summarize
from pilot.retail import Retail
from pilot.runner import run_turn

from .guard import IDS, MODES, SETTINGS, Budget, Journal, plan
from .transport import Metered, credential

ROOT = Path(__file__).resolve().parents[1]
LIVE_ID = "opus-55-canary-v1-live"


def preflight():
    config = plan()
    sources = json.loads((ROOT / "canary/pins.json").read_text())
    for name, expected in sources.items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise Failed("frozen_input_or_source_mismatch")
    benchmark = Retail(None)
    selection = {t.id: t for t in benchmark.load() if t.id in IDS}
    if set(selection) != set(IDS):
        raise Failed("task_selection")
    states = {}
    for task in selection.values():
        sessions = [benchmark.reset(task, mode) for mode in MODES]
        if (
            len(task.turns) != 2
            or sessions[0].fingerprint() != sessions[1].fingerprint()
            or sessions[0].router.sim is sessions[1].router.sim
            or any(s.router.provider is not None for s in sessions)
        ):
            raise Failed("session_isolation")
        states[task.id] = sessions[0].fingerprint()
    # Exercise a real isolated CPU read in a throwaway session before enabling transport.
    probe = benchmark.reset(selection[IDS[0]], "v3_fallback")
    if not probe.route(1, selection[IDS[0]].turns[0])["execution_success"]:
        raise Failed("worker_probe")
    config.update(
        kind="frozen_synthetic_retail_canary",
        python=platform.python_version(),
        input_sha256=sources,
        initial_states=states,
        canary_sha256={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (ROOT / "canary").glob("*.py")
        },
    )
    return config, benchmark, selection


def execute(config, benchmark, selection, path: Path, *, key: str | None):
    # Atomic creation prevents concurrent dispatch and reuse of a previous live allowance.
    path.mkdir(mode=0o700, parents=True, exist_ok=False)
    journal = Journal(path)
    budget = Budget(journal)
    live = key is not None
    config.update(llm="anthropic" if live else "mock", run_id=path.name)
    journal.write("started", config=config)
    rows = []
    stop = False
    for task_id in IDS:
        task = selection[task_id]
        for mode in MODES:
            start = perf_counter_ns()
            env = benchmark.reset(task, mode)
            initial = env.fingerprint()
            if initial != config["initial_states"][task_id] or env.router.provider is not None:
                raise Failed("session_changed")
            turns = []
            for i, request in enumerate(task.turns, 1):
                model = Metered(budget, task_id, mode, i, key=key)
                turn = run_turn(env, mode, i, request, model, SETTINGS)
                turn["count_checks"] = model.count_checks
                # The shared runner records complete() attempts. Exclude failures before dispatch.
                if len(turn["calls"]) > model.sent:
                    turn["pre_dispatch_error"] = turn["calls"].pop()["error"]
                turns.append(turn)
                journal.write("turn", task_id=task_id, mode=mode, trace=turn)
                if turn["failure"] or budget.pending or budget.stopped:
                    stop = True
                    break
            grade = benchmark.evaluate(task, env, turns)
            row = {
                "task_id": task_id,
                "mode": mode,
                "benchmark": benchmark.name,
                "provider": config["llm"],
                "settings_hash": digest(asdict(SETTINGS)),
                "initial_state": initial,
                "final_state": env.fingerprint(),
                "grade": grade,
                "turns": turns,
                "latency_ms": (perf_counter_ns() - start) / 1e6,
            }
            row["metrics"] = summarize([row])[mode]
            row["metrics"]["count_checks"] = sum(t["count_checks"] for t in turns)
            journal.write("task", task_id=task_id, mode=mode, metrics=row["metrics"])
            rows.append(row)
            if (
                stop
                or row["metrics"]["unsafe_attempts"]
                or row["metrics"]["route_errors"]
                or initial != row["final_state"]
            ):
                stop = True
                break
        if stop:
            break
    metrics = summarize(rows)
    for mode, report in metrics.items():
        report["count_checks"] = sum(
            r["metrics"]["count_checks"] for r in rows if r["mode"] == mode
        )
    save(path, config, rows, metrics)
    incomplete = budget.pending or budget.stopped
    measured = live and not incomplete
    totals = {
        "status": "stopped" if stop else "complete",
        "task_modes": len(rows),
        "budget_usd": config["cap_usd"],
        "reserved_usd": budget.reserved / 1e6,
        "estimated_usd": budget.estimated / 1e6 if live and not incomplete else None,
        "known_estimated_usd": budget.estimated / 1e6 if live else None,
        "billed_usd": None,
        "unresolved_reservation": incomplete,
        "reserved_by_task": {k: asdict(v) for k, v in budget.tasks.items()},
        "input_tokens": sum(m["input_tokens"] or 0 for m in metrics.values()) if measured else None,
        "output_tokens": sum(m["output_tokens"] or 0 for m in metrics.values())
        if measured
        else None,
        "messages": sum(m["remote_calls"] for m in metrics.values()),
        "count_checks": sum(m["count_checks"] for m in metrics.values()),
    }
    journal.write("finished", summary=totals)
    (path / "budget.json").write_text(json.dumps(totals, indent=2) + "\n")
    print(path)
    print(json.dumps(totals, indent=2))
    if stop:
        raise Failed("stopped_see_traces")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "command", choices=("preflight", "rehearse", "live"), nargs="?", default="preflight"
    )
    parser.add_argument("--allow-paid-api", action="store_true")
    parser.add_argument("--approve-live-usd", choices=["5"])
    args = parser.parse_args()
    live = args.command == "live"
    if live != args.allow_paid_api or live != (args.approve_live_usd == "5"):
        parser.error("live requires both explicit approval flags, offline commands reject them")
    try:
        config, benchmark, selection = preflight()
        directory = ROOT / "artifacts"
        path = directory / LIVE_ID
        if args.command == "preflight":
            print(
                json.dumps(
                    {
                        **plan(),
                        "verification": "offline passed",
                        "network_calls": 0,
                        "key_format_ok": credential(ROOT) is not None,
                        "live_slot_available": not path.exists(),
                    },
                    indent=2,
                )
            )
            return
        key = credential(ROOT) if live else None
        if live and key is None:
            parser.error("missing or invalid ANTHROPIC_API_KEY")
        if not live:
            path = directory / datetime.now(UTC).strftime("opus-55-dry-%Y%m%dT%H%M%S%fZ")
        execute(config, benchmark, selection, path, key=key)
    except FileExistsError:
        parser.error("run already exists, refusing to restart")
    except Failed as error:
        raise SystemExit(str(error)) from None
    except (ValueError, OSError, KeyError):
        raise SystemExit("local verification or I/O failed, no retry") from None


if __name__ == "__main__":
    main()
