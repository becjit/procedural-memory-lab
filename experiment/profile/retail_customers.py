"""Retrospective customer-disjoint check of the fixed Part 3D rules."""

import csv
import json
import re
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

from . import retail_study as study
from .claude import table
from .report import page_header
from .split import digest
from .subflows import percentage

BASELINE = Path(__file__).resolve().parents[2] / "reports/part-3d-qwen/split.json"
ORDER = re.compile(r"\bW[0-9]{7}\b", re.IGNORECASE)


def references(row):
    """Use account evidence and order references for partitioning only."""
    users, orders = set(), set()

    def collect(fields):
        user = fields.get("user_id")
        if isinstance(user, str) and user.strip():
            users.add(user.strip().casefold())
        for value in [fields.get("order_id"), *fields.get("orders", [])]:
            if isinstance(value, str) and value.strip():
                orders.add(value.strip().lstrip("#").upper())

    lookup_ids = set()
    for _, name, args in study.calls(row):
        collect(args)
    for msg in row["messages"]:
        orders.update(s.upper() for s in ORDER.findall(str(msg.get("content") or "")))
        if msg["role"] == "assistant":
            lookup_ids.update(
                cid for cid, name, _ in study.calls(msg) if cid and name in study.LOOKUPS
            )
        if msg["role"] != "tool":
            continue
        status, result = study.observation(msg)
        if status != "OK":
            continue
        if isinstance(result, dict):
            collect(result)
        elif (msg.get("id") or msg.get("tool_call_id")) in lookup_ids:
            collect({"user_id": result})
    return users, orders


def partition(refs, preview, target):
    """Keep transitive components together. Use only task numbers to order components."""
    groups = []
    for task, (users, orders) in sorted(refs.items()):
        if len(users) != 1:
            raise ValueError("missing or conflicting customer evidence across trials")
        linked = {task}
        keys = {("user", u) for u in users} | {("order", o) for o in orders}
        for group in groups.copy():
            if keys & group[1]:
                linked.update(group[0])
                keys.update(group[1])
                groups.remove(group)
        groups.append((linked, keys))

    def priority(tasks):
        label = ",".join(map(str, sorted(tasks)))
        return sha256(f"retail-customers-v1:{label}".encode()).digest()

    # Deterministic subset sum keeps the test size constant without splitting any group.
    choices = {0: set()}
    eligible = [tasks for tasks, _ in groups if tasks.isdisjoint(preview)]
    for tasks in sorted(eligible, key=priority):
        for size, members in list(choices.items()):
            if size + len(tasks) <= target:
                choices.setdefault(size + len(tasks), members | tasks)
    if target not in choices:
        raise ValueError("no disjoint split of the requested size")
    test = choices[target]
    return {"discovery": sorted(set(refs) - test), "held_out": sorted(test)}


def unique(refs, tasks, field):
    return set().union(*(refs[t][field] for t in tasks))


def coverage(refs, split):
    result = {}
    for i, label in enumerate(("customers", "order_references")):
        train, test = (unique(refs, split[k], i) for k in ("discovery", "held_out"))
        result[label] = {
            "discovery": len(train),
            "held_out": len(test),
            "shared": len(train & test),
        }
    return result


def freeze(files, original):
    refs = defaultdict(lambda: (set(), set()))
    unresolved = 0
    for path in files:
        seen = set()
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                task = int(row["task_id"])
                if task in seen:
                    raise ValueError("duplicate task")
                seen.add(task)
                users, orders = references(row)
                unresolved += not users
                refs[task][0].update(users)
                refs[task][1].update(orders)
        if seen != set(original["discovery"] + original["held_out"]):
            raise ValueError("incomplete trial")
    strict = partition(refs, original["preview"], len(original["held_out"]))
    overlap = coverage(refs, strict)
    if any(v["shared"] for v in overlap.values()):
        raise ValueError("customer or order overlap")
    familiar = unique(refs, original["discovery"], 0)
    seen = [t for t in original["held_out"] if refs[t][0] & familiar]
    return {
        "version": 1,
        "files": original["files"],
        "original_split_sha256": digest(BASELINE),
        "original_overlap": coverage(refs, original),
        "original_familiar": seen,
        "original_unseen": sorted(set(original["held_out"]) - set(seen)),
        "unresolved_trials": unresolved,
        "strict": strict,
        "strict_overlap": overlap,
    }, refs


def evaluate(model, edges, refs, tasks):
    selected = [e for e in edges if e.task in tasks]
    lookups = [e for e in selected if e.current in study.LOOKUPS]
    starts = [e for e in lookups if e.outcome == "OK"]
    proposed = [e for e in starts if e.bound]
    exact = [e for e in proposed if e.bound == (e.target, e.arguments)]
    by_customer = defaultdict(list)
    for e in proposed:
        by_customer[next(iter(refs[e.task][0]))].append(e.bound == (e.target, e.arguments))
    rates = [sum(hits) / len(hits) for hits in by_customer.values()]
    return {
        "tasks": len(tasks),
        "customers": len(unique(refs, tasks, 0)),
        "next_action": study.score(model, selected),
        "identity": {
            "errors": len(lookups) - len(starts),
            "starts": len(starts),
            "proposed": len(proposed),
            "exact": len(exact),
            "mismatches": len(proposed) - len(exact),
            "instead_order": sum(e.target == "get_order_details" for e in proposed),
            "customers_proposed": len(rates),
            "customers_with_mismatch": sum(rate < 1 for rate in rates),
            "customer_mean_agreement": sum(rates) / len(rates) if rates else None,
            "exact_in_successful_runs": sum(e.success for e in exact),
        },
        "order": study.check_pair(selected, "get_user_details", "get_order_details"),
        "product": study.check_pair(selected, "get_order_details", "get_product_details"),
    }


LABELS = {
    "original": "Original · all",
    "original_familiar": "Original · familiar customers",
    "original_unseen": "Original · unseen customers",
    "strict": "Regrouped · unseen customers",
}


def render(data):
    groups = data["groups"]
    strict = data["split"]["strict_overlap"]
    page = page_header(
        "Does account lookup generalize to unseen customers?",
        "Part 3D · Follow-up",
        [
            ("Held-out customers", str(strict["customers"]["held_out"]), "Regrouped evaluation"),
            ("Shared customer IDs", str(strict["customers"]["shared"]), "Across partitions"),
            (
                "Shared order references",
                str(strict["order_references"]["shared"]),
                "Across partitions",
            ),
        ],
    )
    page.append(
        "<p>The middle rows divide the original test set. The last row regroups the same "
        "corpus by customer and order. The evaluations overlap and cannot be added together.</p>"
    )
    rows, scores = [], []
    for key, label in LABELS.items():
        group = groups[key]
        identity = group["identity"]
        rate = identity["customer_mean_agreement"]
        rows.append(
            [
                label,
                group["tasks"],
                group["customers"],
                f"{identity['exact']} / {identity['proposed']}",
                percentage(identity["exact"], identity["proposed"]),
                percentage(rate, 1) if rate is not None else "—",
            ]
        )
        actions = group["next_action"]
        scores.append(
            [
                label,
                actions["scored"],
                *[
                    percentage(actions["correct"][k], actions["scored"])
                    for k in ("global_mode", "last_tool", "context")
                ],
            ]
        )
    page.append(
        table(
            "Identity lookup → account details",
            [
                "Evaluation",
                "Tasks",
                "Customers",
                "Exact / proposed",
                "Per proposal",
                "Mean per customer",
            ],
            rows,
        )
    )
    page.append(
        "<p>The same handwritten rule copies the resolved ID into an account details call. "
        "The mean weights each customer with a proposal equally. Lookup errors and "
        "abstentions are excluded from agreement.</p>"
    )
    result = groups["strict"]["identity"]
    page.append(
        f"<aside><b>What happened when account lookup did not match?</b>"
        f"<p>In the regrouped evaluation {result['mismatches']} proposals differed from the recorded "
        f"action across {result['customers_with_mismatch']} customers. The agent went directly to "
        f"an order in {result['instead_order']} cases. There were also {result['errors']} failed "
        "identity lookups outside the proposal denominator.</p></aside>"
    )
    page.append(
        table(
            "Next assistant action across all tools",
            ["Evaluation", "Scored", "Overall frequency", "Last tool", "Extra context"],
            scores,
        )
    )
    page.append(
        "<p>Rules are fit on the corresponding discovery partition. These percentages "
        "score action names only. A reply or batch is also an action.</p>"
    )
    page.append(
        "<footer>Retrospective check of recorded behavior. No independent replay, "
        "authorization check or savings estimate. See study.json and split.json.</footer></main></body></html>"
    )
    return "\n".join(page)


def run(source, output, snapshot=None):
    files, hashes = study.trials(source)
    original = json.loads(BASELINE.read_bytes())
    if hashes != original["files"] or original["plan_sha256"] != digest(study.PLAN):
        raise ValueError("Part 3D input mismatch")
    frozen, refs = freeze(files, original)
    if snapshot and json.loads(snapshot.read_bytes()) != frozen:
        raise ValueError("customer split mismatch")
    parts = study.load(files, original)
    if study.trials(source)[1] != hashes:
        raise ValueError("changed inputs")
    train, test = parts["discovery"][2], parts["held_out"][2]
    model = study.fit(train)
    groups = {"original": evaluate(model, test, refs, original["held_out"])}
    for key in ("original_familiar", "original_unseen"):
        groups[key] = evaluate(model, test, refs, frozen[key])
    split = frozen["strict"]
    all_edges = train + test
    strict_model = study.fit([e for e in all_edges if e.task in split["discovery"]])
    groups["strict"] = evaluate(strict_model, all_edges, refs, split["held_out"])
    data = {"split": frozen, "groups": groups}
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    for name, item in (("study", data), ("split", frozen)):
        (output / f"{name}.json").write_text(
            json.dumps(item, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    (output / "report.html").write_text(render(data), encoding="utf-8")
    with (output / "identity.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["group", "tasks", "customers", *groups["original"]["identity"]])
        for key, group in groups.items():
            writer.writerow([key, group["tasks"], group["customers"], *group["identity"].values()])
    return data
