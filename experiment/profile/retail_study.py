"""Task-disjoint next-action study for the public Qwen retail export. Never call tools."""

import csv
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

from semantic.encoders import Lexical

from . import subflows
from .adapters import normalize, tool_name
from .analysis import analyze
from .claude import table
from .operations import READ, UNKNOWN
from .report import page_header
from .split import digest

PLAN = Path(__file__).with_name("retail_split.json")
LOOKUPS = {"find_user_id_by_name_zip", "find_user_id_by_email"}
DETAILS = {"get_user_details", "get_order_details", "get_product_details"}
READS = LOOKUPS | DETAILS | {"list_all_product_types"}


def plan():
    data = json.loads(PLAN.read_bytes())
    train, test = data["discovery"], data["held_out"]
    if (len(train), len(test)) != (80, 34) or sorted(train + test) != list(range(114)):
        raise ValueError("invalid task split")
    if set(data["preview"]) - set(train):
        raise ValueError("preview contamination")
    return data


def trials(source):
    files = [source / f"trial_{i}.jsonl" for i in range(1, 4)]
    hashes = {p.name: digest(p) for p in files}
    if len(set(hashes.values())) != 3:
        raise ValueError("duplicate trials")
    return files, hashes


def calls(message):
    raw = message.get("tool_calls") or []
    if not isinstance(raw, list):
        raise TypeError("unexpected tool calls")
    for entry in raw:
        c = entry.get("function", entry)
        args = c.get("arguments")
        if isinstance(args, str):
            args = json.loads(args)
        name = tool_name(c)
        if not name or not isinstance(args, dict):
            raise ValueError("invalid call")
        yield entry.get("id"), name, args


def observation(message):
    value = message.get("content")
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            pass
    if (
        message.get("error")
        or (isinstance(value, dict) and value.get("error"))
        or (isinstance(value, str) and value.lower().startswith("error"))
    ):
        return "Error", None
    if value is None or value == "":
        return "Missing", None
    return "OK", value


def binding(tool, result):
    """Narrow hypotheses fixed before evaluation. No text guessing or choosing among IDs."""
    if tool in LOOKUPS:
        key, value = "user_id", result
    elif tool == "get_user_details" and isinstance(result, dict):
        orders = result.get("orders")
        key = "order_id"
        value = orders[0] if isinstance(orders, list) and len(orders) == 1 else None
    elif tool == "get_order_details" and isinstance(result, dict):
        items = result.get("items")
        if not isinstance(items, list) or not items or not all(isinstance(i, dict) for i in items):
            return None
        ids = {i.get("product_id") for i in items}
        key, value = "product_id", next(iter(ids)) if len(ids) == 1 else None
    else:
        return None
    if isinstance(value, str) and value and not any(c.isspace() for c in value):
        return {
            "user_id": "get_user_details",
            "order_id": "get_order_details",
            "product_id": "get_product_details",
        }[key], {key: value}


@dataclass(frozen=True)
class Edge:
    task: int
    trial: int
    index: int
    previous: str
    current: str
    outcome: str
    bound: tuple | None
    target: str
    arguments: dict | None
    next_ok: bool
    success: bool

    @property
    def context(self):
        return self.previous, self.current, self.outcome, bool(self.bound)


def parse(row, trial):
    """Preserve assistant boundaries. Only a directly adjacent result can close a solo call."""
    task = int(row["task_id"])
    messages = row["messages"]
    if (
        str(task) != str(row["task_id"])
        or not isinstance(messages, list)
        or not messages
        or row["num_messages"] != len(messages)
        or row["reward"] not in (0, 1)
        or row["success"] is not bool(row["reward"])
    ):
        raise ValueError("inconsistent trajectory")
    stream, details, flat = [], [], []
    receipts = Counter(
        msg.get("id") or msg.get("tool_call_id") for msg in messages if msg.get("role") == "tool"
    )
    previous = "Start"
    for pos, msg in enumerate(messages):
        if msg["role"] != "assistant":
            if msg["role"] != "tool":
                if stream:
                    stream[-1].boundary = True
                previous = "Start"
            continue
        step = subflows.Step(str(task), task * 10 + trial, None)
        stream.append(step)
        batch = list(calls(msg))
        result = args = None
        for j, (cid, name, args) in enumerate(batch):
            flat.append((name, args))
            call = subflows.Call(name, READ if name in READS else UNKNOWN, "")
            step.calls[j] = call
            if len(batch) != 1 or pos + 1 == len(messages):
                continue
            reply = messages[pos + 1]
            if (
                reply["role"] == "tool"
                and cid
                and reply.get("requestor", "assistant") == "assistant"
                and receipts[cid] == 1
                and (reply.get("id") or reply.get("tool_call_id")) == cid
            ):
                call.outcome, result = observation(reply)
                call.size = subflows.text_size(reply.get("content"))
                if pos + 2 < len(messages) and messages[pos + 2]["role"] != "assistant":
                    step.boundary = True
        details.append((previous, binding(step.label, result), args))
        previous = step.label

    if (
        not stream
        or len(flat) != row["tool_call_count"]
        or flat != [(name, args) for _, name, args in calls(row)]
    ):
        raise ValueError("inconsistent tool summary")
    edges = []
    for i, (a, b) in enumerate(pairwise(stream)):
        if a.boundary or not a.single or a.single.outcome not in ("OK", "Error"):
            continue
        prev, bound, _ = details[i]
        edges.append(
            Edge(
                task,
                trial,
                i,
                prev,
                a.label,
                a.single.outcome,
                bound,
                b.label,
                details[i + 1][2] if b.single else None,
                bool(b.single and b.single.outcome == "OK"),
                row["success"],
            )
        )
    record = normalize(
        {
            "session_id": f"{task}-{trial}",
            "request_id": f"{task}-{trial}",
            "tools": [name for name, _ in flat],
            "model": row.get("model"),
            "status": "success" if row["success"] else "failed",
            "latency_ms": row["duration_s"] * 1000 if row.get("duration_s") is not None else None,
        },
        True,
    )
    return record, stream, edges


def load(files, split):
    parts = {key: ([], [], []) for key in ("discovery", "held_out")}
    for trial, path in enumerate(files, 1):
        seen = set()
        with path.open(encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                task = int(row["task_id"])
                if task in seen or row["model"] != "Qwen/Qwen3.5-9B":
                    raise ValueError("duplicate task or unexpected model")
                seen.add(task)
                group = "discovery" if task in split["discovery"] else "held_out"
                records, streams, edges = parts[group]
                record, stream, chain = parse(row, trial)
                records.append(record)
                streams.append(stream)
                edges.extend(chain)
        if seen != set(range(114)):
            raise ValueError("incomplete trial")
    return parts


def fit(edges):
    """Predict from tool history and ID availability, never ID values or task rewards."""
    counts = defaultdict(Counter)
    for e in edges:
        for key in (None, e.current, e.context):
            counts[key][e.target] += 1
    return {k: subflows.mode(v) for k, v in counts.items()}


def score(model, edges):
    correct = Counter(global_mode=0, last_tool=0, context=0)
    by_task = defaultdict(Counter)
    gains = losses = 0
    for e in edges:
        base = model[None]
        simple = model.get(e.current, base)
        contextual = model.get(e.context, simple)
        gains += contextual == e.target and simple != e.target
        losses += contextual != e.target and simple == e.target
        for label, guess in zip(correct, (base, simple, contextual), strict=True):
            hit = int(guess == e.target)
            correct[label] += hit
            by_task[e.task][label] += hit
        by_task[e.task]["n"] += 1
    return {
        "scored": len(edges),
        "tasks": len(by_task),
        "correct": dict(correct),
        "paired_vs_last_tool": {
            "corrected": gains,
            "introduced_errors": losses,
            "tasks_improved": sum(v["context"] > v["last_tool"] for v in by_task.values()),
            "tasks_worse": sum(v["context"] < v["last_tool"] for v in by_task.values()),
        },
        "task_mean_accuracy": {
            k: sum(c[k] / c["n"] for c in by_task.values()) / len(by_task) if by_task else None
            for k in correct
        },
    }


def check_pair(edges, a, b):
    cases = [e for e in edges if e.current == a and e.outcome == "OK"]
    matches = [e for e in cases if e.target == b]
    proposed = [e for e in cases if e.bound and e.bound[0] == b]
    exact = [e for e in proposed if e.bound == (e.target, e.arguments)]
    return {
        "opportunities": len(cases),
        "next_name": len(matches),
        "distinct_tasks": len({e.task for e in matches}),
        "proposed": len(proposed),
        "exact": len(exact),
        "mismatches": len(proposed) - len(exact),
        "exact_tasks": len({e.task for e in exact}),
        "exact_with_result_and_reward": sum(e.next_ok and e.success for e in exact),
    }


def shortlist(train, test):
    support = defaultdict(set)
    for e in train:
        if e.outcome == "OK" and e.current in READS and e.target in READS:
            support[e.current, e.target].add(e.task)
    ranked = sorted(
        (p for p in support if len(support[p]) >= 2), key=lambda p: (-len(support[p]), p)
    )
    rows = []
    for a, b in ranked[:10]:
        match = check_pair(train, a, b)
        check = check_pair(test, a, b)
        refs = {}
        for e in train:
            if e.current != a or e.outcome != "OK":
                continue
            kind = "alternative" if e.target != b else "match"
            refs.setdefault(kind, f"trial {e.trial}, task {e.task}, assistant {e.index + 1}")
        rows.append(
            {
                "current": a,
                "next": b,
                **{"discovery_" + k: v for k, v in match.items()},
                **{"held_" + k: v for k, v in check.items()},
                "example": refs["match"],
                "counterexample": refs.get("alternative", ""),
            }
        )
    return rows


def audit(files, split, test):
    """Post-run descriptive checks. Never pass these fields to ranking or prediction."""
    starts = [e for e in test if e.current in LOOKUPS and e.outcome == "OK"]
    proposed = [e for e in starts if e.bound]
    exact = [e for e in proposed if e.bound == (e.target, e.arguments)]
    selected = {(e.trial, e.task, e.index + 1) for e in exact}
    ids = defaultdict(set)
    tokens = Counter()
    metered = with_text = 0
    for trial, path in enumerate(files, 1):
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                task = int(row["task_id"])
                group = "discovery" if task in split["discovery"] else "held_out"
                for _, name, args in calls(row):
                    for tool, field in (
                        ("get_user_details", "user_id"),
                        ("get_order_details", "order_id"),
                    ):
                        if name == tool and isinstance(args.get(field), str):
                            ids[group, field].add(args[field])
                if group == "discovery":
                    continue
                for i, message in enumerate(m for m in row["messages"] if m["role"] == "assistant"):
                    if (trial, task, i) not in selected:
                        continue
                    with_text += bool(str(message.get("content") or "").strip())
                    usage = message.get("usage") or {}
                    keys = ("prompt_tokens", "completion_tokens")
                    if all(type(usage.get(k)) is int and usage[k] >= 0 for k in keys):
                        metered += 1
                        tokens.update({k: usage[k] for k in keys})

    return {
        "detail_call_ids": {
            field: {
                "discovery": len(ids["discovery", field]),
                "held_out": len(ids["held_out", field]),
                "shared": len(ids["discovery", field] & ids["held_out", field]),
            }
            for field in ("user_id", "order_id")
        },
        "identity_to_account": {
            "lookup_errors": sum(e.current in LOOKUPS and e.outcome == "Error" for e in test),
            "starts": len(starts),
            "proposals": len(proposed),
            "exact": len(exact),
            "exact_tasks": len({e.task for e in exact}),
            "exact_in_successful_runs": sum(e.success for e in exact),
            "exact_with_text": with_text,
            "exact_with_usage": metered,
            "associated_tokens": dict(tokens) if metered else None,
            "other_next_actions": dict(
                Counter(e.target for e in proposed if e.bound != (e.target, e.arguments))
            ),
        },
    }


def render(data):
    scorecard = data["held_out"]
    n = scorecard["scored"]
    page = page_header(
        "Does the next read follow from the last?",
        "Part 3D · Local import · Qwen retail format",
        [
            ("Discovery", "80 tasks", "Three trials per task"),
            ("Held out", "34 tasks", f"{scorecard['tasks']} tasks with scored transitions"),
            ("Scored transitions", str(n), "Includes failed trajectories and replies"),
        ],
    )
    page.append(
        "<p>Source identity depends on the supplied files. See split.json for hashes. "
        "Historical behavior can be incorrect. No tools ran and savings are unknown.</p>"
    )
    page.append(
        table(
            "Predicting the next assistant action",
            ["Discovery rule", "Correct", "Per transition", "Mean across tasks"],
            [
                [
                    name,
                    scorecard["correct"][key],
                    subflows.percentage(scorecard["correct"][key], n),
                    subflows.percentage(scorecard["task_mean_accuracy"][key], 1) if n else "—",
                ]
                for key, name in [
                    ("global_mode", "Overall frequency"),
                    ("last_tool", "Last tool"),
                    ("context", "Previous tool, last tool, result status and ID availability"),
                ]
            ],
        )
    )
    page.append(
        "<p>Each rule sees the same held-out boundaries. A reply without a tool and "
        "a batch of tools are distinct actions. Correct predictions need only match "
        "the action label in this table.</p>"
    )
    page.append(
        table(
            "Read pairs ranked by distinct discovery tasks",
            [
                "Observed pair",
                "Discovery tasks",
                "Held-out next name / starts",
                "Exact arguments / proposed",
                "Wrong proposals",
                "Exact in distinct tasks",
            ],
            [
                [
                    r["current"] + " → " + r["next"],
                    r["discovery_distinct_tasks"],
                    f"{r['held_next_name']} / {r['held_opportunities']}",
                    f"{r['held_exact']} / {r['held_proposed']}"
                    if r["held_proposed"]
                    else "No proposal",
                    r["held_mismatches"],
                    r["held_exact_tasks"],
                ]
                for r in data["pairs"]
            ],
        )
    )
    page.append(
        "<p>A proposal uses only one unambiguous identifier from the current result. "
        "Wrong proposals include cases where the agent replied or chose another action. "
        "Rows overlap. No permission, policy or business correctness is inferred.</p>"
    )
    audit_data = data["audit"]
    match = audit_data["identity_to_account"]
    page.append(
        f"<h2>Closer look at identity lookup → account details</h2>"
        f"<aside><b>{match['exact']} of {match['proposals']} proposals matched the tool and arguments.</b>"
        f"<p>These occurred across {match['exact_tasks']} tasks. "
        f"{match['exact_in_successful_runs']} matches were in successful runs. "
        f"The comparison excludes {match['lookup_errors']} lookup errors. "
        "Even an exact match can be unnecessary or unauthorized.</p></aside>"
    )
    if match["associated_tokens"]:
        usage = match["associated_tokens"]
        page.append(
            f"<p>Across {match['exact_with_usage']} metered matching responses the export records "
            f"{usage['prompt_tokens']:,} prompt tokens and {usage['completion_tokens']:,} completion tokens. "
            "These include prior context. Avoidable costs require a separate experiment.</p>"
        )
    page.append(
        table(
            "Overlap across tasks in the two partitions",
            ["Distinct IDs in detail calls", "Discovery", "Held out", "In both"],
            [
                [key, row["discovery"], row["held_out"], row["shared"]]
                for key, row in audit_data["detail_call_ids"].items()
            ],
        )
    )
    page.append(
        table(
            "Inspect discovery examples in the local files",
            ["Pair", "First occurrence", "Same start, different next action"],
            [
                [r["current"] + " → " + r["next"], r["example"], r["counterexample"]]
                for r in data["pairs"]
            ],
        )
    )
    page.append(
        "<footer>Assistant positions are one-based within a trial and task. "
        "See pairs.csv and study.json. Independent replay is pending.</footer></main></body></html>"
    )
    return "\n".join(page)


def run(source, output, snapshot=None):
    split = plan()
    files, hashes = trials(source)
    frozen = {**split, "files": hashes, "plan_sha256": digest(PLAN)}
    if snapshot and json.loads(snapshot.read_bytes()) != frozen:
        raise ValueError("snapshot changed")
    parts = load(files, split)
    records, streams, train = parts["discovery"]
    test_records, _, test = parts["held_out"]
    if not train or not test:
        raise ValueError("no resolved transitions")
    data = {
        "version": 1,
        "coverage": {
            name: {
                "assistant_messages": sum(map(len, streams_part)),
                "matched_results": sum(
                    bool(step.single and step.single.outcome in ("OK", "Error"))
                    for stream in streams_part
                    for step in stream
                ),
                "unresolved_single_calls": sum(
                    bool(step.single and step.single.outcome == "Missing")
                    for stream in streams_part
                    for step in stream
                ),
                "multi_call_messages": sum(
                    len(step.calls) > 1 for stream in streams_part for step in stream
                ),
                "transitions": len(edges),
            }
            for name, (_, streams_part, edges) in parts.items()
        },
        "source": frozen,
        "model": "Qwen/Qwen3.5-9B",
        "description": "Local files, unverified provenance. Agreement only. No savings measured.",
        "discovery": analyze(records, {"metadata_only": True}),
        "subflows": subflows.analyze(streams, Lexical(), 0.75),
        "held_out_profile": analyze(test_records, {"metadata_only": True}, inspect=True),
        "held_out": score(fit(train), test),
        "pairs": shortlist(train, test),
        "audit": audit(files, split, test),
    }
    if trials(source)[1] != hashes:
        raise ValueError("files changed during import")
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    for name, obj in [("split", frozen), ("study", data)]:
        (output / f"{name}.json").write_text(
            json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    with (output / "pairs.csv").open("w", encoding="utf-8", newline="") as f:
        if data["pairs"]:
            writer = csv.DictWriter(f, fieldnames=list(data["pairs"][0]))
            writer.writeheader()
            writer.writerows(data["pairs"])
    (output / "report.html").write_text(render(data), encoding="utf-8")
    return data
