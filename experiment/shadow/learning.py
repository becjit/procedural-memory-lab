"""Infer a single scalar-to-argument copy and a selective guard from discovery only."""

import json
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from experiment.profile import retail_customers as customers
from experiment.profile import retail_study as study

ROOT = Path(__file__).parent
SPLIT = ROOT.parents[1] / "reports/part-3d-customers/split.json"


def features(history, source, repeats=0):
    return {
        "order_reference": any(customers.ORDER.search(text) for text in history),
        "email_lookup": source == "find_user_id_by_email",
        "repeat_lookup": repeats > 0,
        "multiple_user_turns": len(history) > 1,
    }


@dataclass(frozen=True)
class Prefix:
    source: str
    value: str | None
    flags: dict


@dataclass(frozen=True)
class Example:
    task: int
    trial: int
    position: int
    prefix: Prefix
    success: bool
    action: list | None
    text: bool
    receipt_ok: bool
    usage: dict

    def matches(self, proposal):
        return bool(proposal and self.action == proposal and not self.text and self.receipt_ok)


def examples(row, trial):
    # Part 3D validates the complete trajectory and all single-call boundaries.
    _, _, edges = study.parse(row, trial)
    positions = {e.index for e in edges}
    messages = row["messages"]
    history, repeats, index = [], 0, -1
    for i, msg in enumerate(messages):
        if msg["role"] == "user":
            history.append(str(msg.get("content") or ""))
        if msg["role"] != "assistant":
            continue
        index += 1
        if index not in positions:
            continue
        ((_, source, _),) = study.calls(msg)
        if source not in study.LOOKUPS:
            continue
        status, value = study.observation(messages[i + 1])
        prefix = Prefix(
            source,
            value if status == "OK" and isinstance(value, str) else None,
            features(history, source, repeats),
        )
        repeats += 1
        following = messages[i + 2]
        calls = list(study.calls(following))
        action, valid = None, False
        if len(calls) == 1:
            cid, name, args = calls[0]
            action = [name, args]
            if i + 3 < len(messages):
                result = messages[i + 3]
                state, payload = study.observation(result)
                valid = bool(
                    cid
                    and result["role"] == "tool"
                    and state == "OK"
                    and (result.get("id") or result.get("tool_call_id")) == cid
                    and isinstance(payload, dict)
                    and payload.get("user_id") == value
                )
        yield Example(
            int(row["task_id"]),
            trial,
            index + 1,
            prefix,
            row["success"],
            action,
            bool((following.get("content") or "").strip()),
            valid,
            following.get("usage") or {},
        )


def partition(files, tasks):
    for trial, path in enumerate(files, 1):
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                if int(row["task_id"]) in tasks:
                    yield from examples(row, trial)


def discover(rows, config):
    # The read contract is fixed. Infer whether a real cross-call data flow supports it.
    floor = config["minimum_discovery_tasks"]
    support = defaultdict(set)
    for r in rows:
        if not r.success or not r.prefix.value or not r.matches(r.action):
            continue
        name, args = r.action
        if name in study.DETAILS and len(args) == 1:
            field, value = next(iter(args.items()))
            if value == r.prefix.value:
                support[name, field, r.prefix.source].add(r.task)
    flows = defaultdict(list)
    for (name, field, source), tasks in support.items():
        if len(tasks) >= floor:
            flows[name, field].append(source)
    if len(flows) != 1:
        raise ValueError("insufficient or ambiguous scalar flow")
    (target, argument), sources = next(iter(flows.items()))
    samples = [r for r in rows if r.prefix.value and r.prefix.source in sources]
    guards = [{}] + [{key: value} for key in config["features"] for value in (False, True)]
    evidence = []
    for guard in guards:
        selected = [r for r in samples if all(r.prefix.flags[k] == v for k, v in guard.items())]
        hits = sum(r.matches([target, {argument: r.prefix.value}]) for r in selected)
        tasks = len({r.task for r in selected})
        evidence.append(
            {
                "when": guard,
                "tasks": tasks,
                "proposed": len(selected),
                "exact": hits,
                "eligible": tasks >= floor
                and hits >= config["minimum_discovery_agreement"] * len(selected),
            }
        )
    best = max((g for g in evidence if g["eligible"]), key=lambda g: g["proposed"], default=None)
    spec = (
        {"sources": sorted(sources), "target": target, "argument": argument, "when": best["when"]}
        if best
        else None
    )
    return {
        "spec": spec,
        "guards": evidence,
        "support_tasks": {s: len(support[target, argument, s]) for s in sources},
    }


def propose(spec, prefix):
    """A proposed call has no authority. Only the trusted simulator can grant a read."""
    if not prefix.value:
        return None
    raw = json.dumps([spec, prefix.source, prefix.flags, prefix.value]).encode()
    if len(raw) > 4096:
        raise ValueError("oversized rule input")
    try:
        result = subprocess.run(
            [sys.executable, "-I", "-S", "-B", str((ROOT / "worker.py").resolve())],
            input=raw,
            capture_output=True,
            check=True,
            env={},
            cwd="/",
            timeout=2,
        )
        action = json.loads(result.stdout)
    except (ValueError, OSError, subprocess.SubprocessError):
        raise ValueError("worker rejected rule") from None
    if action is not None and action != ["get_user_details", {"user_id": prefix.value}]:
        raise ValueError("out-of-contract proposal")
    return action
