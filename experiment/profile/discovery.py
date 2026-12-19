"""Cross-session discovery on a fixed sample. No command or procedure execution."""

import csv
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from semantic.encoders import BGEEncoder, Lexical

from .adapters import ingest
from .analysis import masked_example, signature, wording_groups
from .claude import TOKENS, read_sessions, table
from .operations import READ, UNKNOWN, WRITE, operation
from .report import page_header
from .split import digest, discovery_files

DEMO = Path(__file__).with_name("demo.jsonl")
# USD per million tokens, standard API scenario. Never a subscription invoice.
OPUS = "claude-opus-5-5"
RATES = {
    "input_tokens": 4,
    "output_tokens": 20,
    "cache_read_input_tokens": 0.20,
    "ephemeral_5m_input_tokens": 5,
    "ephemeral_1h_input_tokens": 8,
}


def price(message):
    if message.get("model") != OPUS:
        return None
    usage = message.get("usage") or {}
    writes = usage.get("cache_creation") or {}
    if any(type(usage.get(k)) is not int or usage[k] < 0 for k in TOKENS):
        return None
    counts = {k: usage[k] for k in TOKENS if k != "cache_creation_input_tokens"}
    for k in ("ephemeral_5m_input_tokens", "ephemeral_1h_input_tokens"):
        x = writes.get(k, 0)
        if type(x) is not int or x < 0:
            return None
        counts[k] = x
    if (
        counts["ephemeral_5m_input_tokens"] + counts["ephemeral_1h_input_tokens"]
        != usage["cache_creation_input_tokens"]
    ):
        return None
    return sum(counts[k] * rate for k, rate in RATES.items()) / 1_000_000


@dataclass
class Case:
    session: str
    text: str = ""
    tools: tuple = ()
    steps: list = field(default_factory=list)
    calls: int = 0
    usd: float | None = None
    complete: bool = False
    demo_example: str = ""

    @property
    def risk(self):
        risks = {risk for _, risk in self.steps}
        return WRITE if WRITE in risks else UNKNOWN if UNKNOWN in risks else READ


def coding(source, split):
    cases = {}
    shell = Counter()

    def observe(turn, kind, item):
        case = cases.setdefault(id(turn), Case(turn.session))
        if kind == "prompt":
            text = item.get("content")
            if isinstance(text, list):
                text = " ".join(
                    x["text"]
                    for x in text
                    if x.get("type") == "text" and isinstance(x.get("text"), str)
                )
            if isinstance(text, str):
                case.text = text
        if kind == "usage":
            amount = price(item)
            if not case.calls:
                case.usd = amount
            elif amount is None:
                case.usd = None
            elif case.usd is not None:
                case.usd += amount
            case.calls += 1
        if kind == "tool":
            step = operation(item)
            case.steps.append(step)
            if item.get("name") == "Bash":
                shell[step] += 1

    turns, *_ = read_sessions(discovery_files(source, split), observe)
    for turn in turns.values():
        case = cases[id(turn)]
        case.tools = tuple(turn.tools.values())
        case.complete = bool(
            case.calls and not turn.usage["tool_errors"] and not turn.usage["missing_results"]
        )
    return list(cases.values()), shell


def retail():
    cases = []
    for r in ingest(DEMO)[0]:
        tools = r.sequence or ()
        safety = READ if r.read_only else WRITE if r.read_only is False else UNKNOWN
        complete = (
            r.status == "success"
            and r.authorized is True
            and {"arguments", "observation", "answer", "policy_version"} <= r.present
        )
        cases.append(
            Case(
                r.session,
                r.text or "",
                tools,
                [(t, safety) for t in tools],
                r.model_calls or 0,
                r.cost_usd,
                complete,
                masked_example(r.text or "") or "",
            )
        )
    return cases, Counter()


def summary(rows):
    known = [r.usd for r in rows if r.usd is not None]
    return {
        "requests": len(rows),
        "sessions": len({r.session for r in rows}),
        "responses": sum(r.calls for r in rows),
        "priced": len(known),
        "associated_usd": round(sum(known), 8) if known else None,
    }


def recurring(rows, key):
    groups = defaultdict(list)
    for r in rows:
        groups[key(r)].append(r)
    return [g for g in groups.values() if len({r.session for r in g}) >= 2]


def screen(cases, encoder, threshold):
    stages = {"All requests": summary(cases)}
    groups = recurring([c for c in cases if c.tools and "Other" not in c.tools], lambda c: c.tools)
    stages["Repeated tool names"] = summary([r for g in groups for r in g])
    groups = [s for g in groups for s in recurring(g, lambda r: tuple(r.steps))]
    groups = [g for g in groups if all(k != "Unknown" for k, _ in g[0].steps)]
    stages["Repeated operation sequence"] = summary([r for g in groups for r in g])
    ops = []
    for g in groups:
        ops.append(
            {"operations": " → ".join(k for k, _ in g[0].steps), "risk": g[0].risk, **summary(g)}
        )
    ops.sort(key=lambda r: (-(r["associated_usd"] or 0), -r["requests"]))
    clusters = []
    compared = []
    for group in groups:
        # Exclude brief confirmations where the task depends on prior context.
        explicit = [r for r in group if len(signature(r.text).split()) >= 3]
        if len({r.session for r in explicit}) < 2:
            continue
        compared.extend(explicit)
        matches, _, _, _ = wording_groups(explicit, encoder, threshold, limit=len(explicit))
        clusters.extend(g for g in matches if len({r.session for r in g}) >= 2)
    stages["Comparable prompts (3+ words)"] = summary(compared)
    stages["Similar wording and operations"] = summary([r for g in clusters for r in g])
    ranked = []
    review = []
    for i, group in enumerate(clusters, 1):
        sample = group[0]
        clean = [r for r in group if r.complete and r.risk == READ]
        if len({r.session for r in clean}) >= 2:
            review.extend(clean)
            action = "Review"
        elif sample.risk == READ:
            action = "Incomplete evidence"
        else:
            action = "Exclude"
        ranked.append(
            {
                "group": i,
                "demo_example": sample.demo_example,
                "operations": " → ".join(k for k, _ in sample.steps),
                "risk": sample.risk,
                "action": action,
                **summary(group),
            }
        )
    stages["Inspection groups for review"] = summary(review)
    ranked.sort(key=lambda r: (-(r["associated_usd"] or 0), -r["requests"]))
    return {"stages": stages, "ranked": ranked, "operations": ops}


def run(source, split, model, output):
    encoder = BGEEncoder("cpu") if model == "bge" else Lexical()
    threshold = 0.90 if model == "bge" else 0.75
    rows, shell = coding(source, split) if source else retail()
    if not rows:
        raise ValueError("no human prompts")
    data = screen(rows, encoder, threshold)
    data["cross_check"] = similarity_check(rows, encoder, threshold)
    data.update(
        encoder=encoder.metadata,
        threshold=threshold,
        source="Claude Code discovery sessions" if source else "Synthetic retail fixture",
        source_sha256=digest(split or DEMO),
        price_kind="API-equivalent" if source else "Synthetic",
        rates_per_million={OPUS: RATES} if source else {},
        shell=[{"family": k[0], "risk": k[1], "count": n} for k, n in shell.most_common()],
    )
    save(data, output)
    return data


def similarity_check(rows, encoder, threshold):
    """Check every cross-session pair, independent of greedy representatives."""
    eligible = [c for c in rows if c.tools and len(signature(c.text).split()) >= 3]
    vectors = [encoder.encode(signature(r.text)) for r in eligible]
    matches = set()
    aligned = set()
    closest = None
    # Use a local dot product per row. Avoid holding an N by N similarity matrix.
    if isinstance(encoder, BGEEncoder) and vectors:
        matrix = encoder.torch.tensor(vectors)

        def scores(i):
            return (matrix[:i] @ matrix[i]).tolist()
    else:
        sparse = [[(j, v) for j, v in enumerate(vec) if v] for vec in vectors]

        def scores(i):
            return (sum(v * vec[j] for j, v in sparse[i]) for vec in vectors[:i])

    for i, r in enumerate(eligible):
        for j, score in enumerate(scores(i)):
            other = eligible[j]
            if r.session == other.session:
                continue
            same = (
                r.tools == other.tools
                and r.steps == other.steps
                and "Other" not in r.tools
                and all(k != "Unknown" for k, _ in r.steps)
            )
            if same:
                closest = max(score, closest if closest is not None else -1)
            if score >= threshold:
                matches.update((i, j))
                if same:
                    aligned.update((i, j))
    return {
        "tool_prompts_checked": len(eligible),
        "wording_matches": len(matches),
        "aligned_matches": len(aligned),
        "highest_aligned_cosine": closest,
    }


def dollars(obj):
    amount = obj["associated_usd"]
    return f"${amount:,.4f}" if amount is not None else "—"


def save(data, output):
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    (output / "discovery.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    for name in ("ranked", "operations", "shell"):
        fields = (
            ["family", "risk", "count"]
            if name == "shell"
            else [
                "operations",
                "risk",
                "requests",
                "sessions",
                "responses",
                "priced",
                "associated_usd",
            ]
        )
        if name == "ranked":
            fields = ["group", "demo_example", "action", *fields]
        with (output / (name + ".csv")).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(data[name])
    stages = data["stages"]
    first = stages["All requests"]
    last = stages["Inspection groups for review"]
    diag = data["cross_check"]
    metrics = [
        ("Requests", f"{first['requests']:,}", f"{first['sessions']} sessions"),
        (
            data["price_kind"] + " cost",
            dollars(first),
            f"Prices for {first['priced']}/{first['requests']} requests",
        ),
        ("Matching groups", str(len(data["ranked"])), "Wording and operations"),
        ("Requests for review", str(last["requests"]), "Inspection only"),
    ]
    page = page_header("Workflow discovery", data["source"], metrics)
    page.append(
        "<aside><b>"
        + (
            "Check outcomes and authorization independently before replay."
            if last["requests"]
            else "No inspection workflow cleared this screen."
        )
        + "</b><p>Associated cost covers whole requests, including failures. Avoidable cost and net savings remain unknown.</p></aside>"
    )
    page.append(
        table(
            "From repetition to review",
            ["Filter", "Requests", "Sessions", "Responses", "Priced", "Associated USD"],
            [
                [name, r["requests"], r["sessions"], r["responses"], r["priced"], dollars(r)]
                for name, r in stages.items()
            ],
        )
    )
    page.append(
        f"<p>At cosine similarity ≥ {data['threshold']}, {diag['wording_matches']} of {diag['tool_prompts_checked']} tool-using prompts with at least three normalized words matched wording in another session. {diag['aligned_matches']} also matched the operation sequence. This pairwise check is independent of group assignment.</p>"
    )
    for name, title in [
        ("ranked", "Similar requests ranked by associated cost"),
        ("operations", "Repeated operations before wording checks"),
    ]:
        if data[name]:
            page.append(
                table(
                    title,
                    ["Operations", "Risk", "Action", "Requests", "Sessions", "Associated USD"],
                    [
                        [
                            r["operations"]
                            + (" · " + r["demo_example"] if r.get("demo_example") else ""),
                            r["risk"],
                            r.get("action", "Unverified"),
                            r["requests"],
                            r["sessions"],
                            dollars(r),
                        ]
                        for r in data[name][:15]
                    ],
                )
            )
    if data["shell"]:
        page.append(
            table(
                "Bash calls by leading operation",
                ["Family", "Assessment", "Calls"],
                [[r["family"], r["risk"], r["count"]] for r in data["shell"]],
            )
        )
        page.append(
            "<p>Shell labels are heuristic. Compounds, scripts and unrecognized commands are excluded from inspection review. Never treat a label as permission to run a command.</p>"
        )
    page.append(
        "<footer>At least two distinct sessions required per group. Model and pricing assumptions are in discovery.json. Full rankings are in the CSV files.</footer></main></body></html>"
    )
    (output / "report.html").write_text("\n".join(page), encoding="utf-8")
