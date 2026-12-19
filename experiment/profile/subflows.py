"""Find repeated response boundaries in the discovery partition. Never execute tools."""

import csv
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import pairwise
from statistics import median

from semantic.encoders import BGEEncoder, Lexical

from .analysis import signature
from .claude import read_sessions, table
from .discovery import OPUS, RATES, price
from .operations import READ, UNKNOWN, WRITE, operation
from .report import page_header
from .split import digest, discovery_files


def text_size(payload):
    """UTF-8 bytes of text results. An image or missing content has unknown size."""
    if isinstance(payload, str):
        return len(payload.encode("utf-8"))
    if isinstance(payload, list) and all(
        isinstance(x, dict) and x.get("type") == "text" and isinstance(x.get("text"), str)
        for x in payload
    ):
        return sum(len(x["text"].encode("utf-8")) for x in payload)
    return None


@dataclass
class Call:
    name: str
    risk: str
    description: str
    outcome: str = "Missing"
    size: int | None = None


@dataclass(eq=False)
class Step:
    session: str
    prompt: int
    usd: float | None
    calls: dict = field(default_factory=dict)
    boundary: bool = False

    @property
    def label(self):
        if not self.calls:
            return "No tool"
        return self.single.name if self.single else "Multiple tools"

    @property
    def single(self):
        return next(iter(self.calls.values())) if len(self.calls) == 1 else None


def timelines(files):
    """Keep one step per model message and bind results before the next response."""
    streams = defaultdict(list)
    seen = {}
    active = {}

    def observe(turn, kind, item):
        key = id(turn)
        steps = streams[key]
        if kind == "break":
            if steps:
                steps[-1].boundary = True
            active.pop(key, None)
            return
        if kind == "result":
            if key not in active:
                return
            call = active[key].calls.get(item["tool_use_id"])
            if call:
                if call.outcome != "Missing":
                    call.outcome = "Conflicting"
                    call.size = None
                else:
                    call.outcome = "Error" if item.get("is_error") else "OK"
                    call.size = text_size(item.get("content"))
            return
        response, msg = item
        if response not in seen:
            step = Step(turn.session, key, price(msg))
            steps.append(step)
            active[key] = seen[response] = step
        else:
            step = seen[response]
            if active.get(key) is not step:
                step.boundary = True
                if steps:
                    steps[-1].boundary = True
                return
        blocks = msg.get("content")
        for block in blocks if isinstance(blocks, list) else []:
            if block.get("type") != "tool_use":
                continue
            name, risk = operation(block)
            brief = (
                (block.get("input") or {}).get("description")
                if block.get("name") == "Bash"
                else None
            )
            words = signature(brief) if isinstance(brief, str) else ""
            call = Call(name, risk, words if len(words.split()) >= 3 else "")
            previous = step.calls.setdefault(block["id"], call)
            if (previous.name, previous.risk) != (name, risk):
                previous.outcome = "Conflicting"

    prompts, *_ = read_sessions(files, timeline=observe)
    return list(streams.values()), len(prompts)


def cost(steps):
    values = [step.usd for step in set(steps) if step.usd is not None]
    return round(sum(sorted(values)), 8) if values else None


def mode(counts):
    return min(counts, key=lambda k: (-counts[k], k)) if counts else None


def predict(edges):
    """Compare a family + result-status rule to a constant next-action baseline."""
    by_family = defaultdict(Counter)
    by_session = defaultdict(Counter)
    overall = Counter()
    session = defaultdict(Counter)
    for a, b in edges:
        key = (a.label, a.single.outcome)
        by_family[key][b.label] += 1
        by_session[a.session, key][b.label] += 1
        overall[b.label] += 1
        session[a.session][b.label] += 1
    scores = defaultdict(Counter)
    for a, b in edges:
        key = (a.label, a.single.outcome)
        guess = mode(by_family[key] - by_session[a.session, key])
        if guess is None:
            continue
        base = mode(overall - session[a.session])
        for label in (a.label, "All"):
            scores[label].update(
                scored=1, correct=int(guess == b.label), baseline=int(base == b.label)
            )
    return scores


def neighbors(windows, encoder, encode):
    """Score the weakest aligned description. Each neighbor must come from another session."""
    if len({w[0].session for w in windows}) < 2:
        return
    columns = [
        [encode(s.single.description) for s in column] for column in zip(*windows, strict=True)
    ]
    if isinstance(encoder, BGEEncoder):
        matrices = [encoder.torch.tensor(col) for col in columns]

        def scores(i):
            values = matrices[0] @ matrices[0][i]
            for m in matrices[1:]:
                values = encoder.torch.minimum(values, m @ m[i])
            return values.tolist()
    else:

        def scores(i):
            sparse = [[(k, v) for k, v in enumerate(col[i]) if v] for col in columns]
            return [
                min(
                    sum(v * col[j][k] for k, v in nz)
                    for col, nz in zip(columns, sparse, strict=True)
                )
                for j in range(len(windows))
            ]

    for i, w in enumerate(windows):
        values = scores(i)
        peers = [j for j, x in enumerate(windows) if x[0].session != w[0].session]
        yield w, max(values[j] for j in peers), values, peers


def analyze(streams, encoder, threshold):
    steps = [s for stream in streams for s in stream]
    calls = defaultdict(list)
    for s in steps:
        for call in s.calls.values():
            calls[call.name].append((s, call))
    edges = [
        (a, b)
        for stream in streams
        for a, b in pairwise(stream)
        if not a.boundary and a.single and a.single.outcome in {"Error", "OK"}
    ]
    following = dict(edges)
    scores = predict(edges)
    families = []
    for name, items in calls.items():
        issuing = {s for s, _ in items}
        only = {s for s in issuing if s.single}
        after = {following[s] for s in only if s in following}
        sizes = [c.size for _, c in items if c.size is not None]
        families.append(
            {
                "family": name,
                "calls": len(items),
                "prompts": len({s.prompt for s in issuing}),
                "sessions": len({s.session for s in issuing}),
                "errors": sum(c.outcome == "Error" for _, c in items),
                "unresolved": sum(c.outcome not in {"OK", "Error"} for _, c in items),
                "measured_results": len(sizes),
                "bytes": sum(sizes) if sizes else None,
                "median_bytes": median(sizes) if sizes else None,
                "issuing_responses": len(issuing),
                "solo": len(only),
                "followups": len(after),
                "around_usd": cost(only | after),
                "scored": scores[name]["scored"],
                "correct": scores[name]["correct"],
                "baseline": scores[name]["baseline"],
            }
        )
    families.sort(key=lambda r: (-(r["around_usd"] or 0), r["family"]))
    groups = defaultdict(list)
    for stream in streams:
        for n in (1, 2, 3):
            for i in range(len(stream) - n + 1):
                w = stream[i : i + n]
                if not all(s in following for s in w[:-1]):
                    continue
                if not all(
                    s.single and s.single.outcome == "OK" and s.label not in {"Other", "Unknown"}
                    for s in w
                ):
                    continue
                groups[tuple((s.label, s.single.risk) for s in w)].append(w)
    encode = lru_cache(maxsize=None)(encoder.encode)
    patterns = []
    singles = []
    diagnostics = []
    retrieval = Counter()
    selective = Counter()
    thresholds = sorted({0.75, 0.8, 0.85, 0.9, 0.95, threshold})
    for n in (1, 2, 3):
        diagnostics.append(
            {
                "length": n,
                "recurring": 0,
                "described": 0,
                "comparable": 0,
                "best": None,
                "at_least": {str(t): 0 for t in thresholds},
            }
        )
    recurring = set()
    semantic = set()
    inspection = set()
    inspection_before_text = set()
    for key, windows in groups.items():
        sessions = {w[0].session for w in windows}
        if len(sessions) < 2:
            continue
        risks = {r for _, r in key}
        risk = WRITE if WRITE in risks else UNKNOWN if UNKNOWN in risks else READ
        length = len(key)
        diag = diagnostics[length - 1]
        described = [w for w in windows if all(s.single.description for s in w)]
        diag["recurring"] += len(windows)
        diag["described"] += len(described)
        matches = []
        for w, score, values, peers in neighbors(described, encoder, encode):
            diag["comparable"] += 1
            diag["best"] = max(diag["best"] if diag["best"] is not None else -1, round(score, 6))
            for t in thresholds:
                diag["at_least"][str(t)] += int(score >= t)
            if score >= threshold:
                matches.append(w)
            # Single-action retrieval has no access to the next response when matching.
            if length == 1 and w[0] in following:
                known = [j for j in peers if described[j][0] in following]
                if not known:
                    continue
                choice = max(known, key=values.__getitem__)
                closest = described[choice][0]
                label = following[w[0]].label
                counts = Counter(following[described[j][0]].label for j in known)
                scorecard = {
                    "scored": 1,
                    "correct": int(following[closest].label == label),
                    "baseline": int(mode(counts) == label),
                }
                retrieval.update(scorecard)
                if values[choice] >= threshold:
                    selective.update(scorecard)
        stats = {
            "operations": " → ".join(name for name, _ in key),
            "risk": risk,
            "occurrences": len(windows),
            "prompts": len({w[0].prompt for w in windows}),
            "sessions": len(sessions),
            "described": len(described),
            "similar": len(matches),
        }
        if length == 1:
            singles.append(
                {
                    **stats,
                    "issuer_usd": cost(w[0] for w in windows),
                    "similar_issuer_usd": cost(w[0] for w in matches),
                }
            )
            continue
        middle = {s for w in windows for s in w[1:]}
        similar = {s for w in matches for s in w[1:]}
        recurring.update(middle)
        semantic.update(similar)
        if risk == READ:
            inspection.update(similar)
            inspection_before_text.update(middle)
        patterns.append(
            {
                **stats,
                "internal_responses": len(middle),
                "internal_usd": cost(middle),
                "similar_usd": cost(similar),
            }
        )
    singles.sort(key=lambda r: (-(r["similar_issuer_usd"] or 0), -r["occurrences"]))
    patterns.sort(
        key=lambda r: (-(r["similar_usd"] or 0), -(r["internal_usd"] or 0), r["operations"])
    )
    scope = {}
    for label, subset in [
        ("All responses", steps),
        ("Recurring internal steps", recurring),
        ("Inspection before text check", inspection_before_text),
        ("Matching descriptions", semantic),
        ("Inspection with matching descriptions", inspection),
    ]:
        scope[label] = {
            "responses": len(subset),
            "priced": sum(s.usd is not None for s in subset),
            "usd": cost(subset),
        }
    return {
        "diagnostics": diagnostics,
        "single_actions": singles,
        "retrieval": dict(retrieval),
        "selective": dict(selective),
        "families": families,
        "patterns": patterns,
        "scope": scope,
        "observed_edges": len(edges),
        "prediction": dict(scores["All"]),
        "multi_tool_responses": sum(len(s.calls) > 1 for s in steps),
    }


def percentage(count, total):
    return f"{count / total:.1%}" if total else "—"


def dollars(value):
    return f"${value:.3f}" if value is not None else "—"


def save(data, output):
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    (output / "subflows.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    for group in ("families", "patterns", "single_actions"):
        with (output / (group + ".csv")).open("w", encoding="utf-8", newline="") as stream:
            rows = data[group]
            if rows:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    scope = data["scope"]
    total = scope["All responses"]
    repeated = scope["Recurring internal steps"]
    matched = scope["Matching descriptions"]
    inspected = scope["Inspection with matching descriptions"]
    page = page_header(
        "Sub-workflow discovery",
        "Claude Code · Discovery partition",
        [
            ("Human prompts", f"{data['prompts']:,}", f"{data['sessions']} sessions"),
            (
                "Model responses",
                f"{total['responses']:,}",
                f"{data['multi_tool_responses']} with multiple calls",
            ),
            ("Repeated internal steps", f"{repeated['responses']:,}", "Distinct model responses"),
            (
                "Matching descriptions",
                str(matched["responses"]),
                f"{inspected['responses']} inspection steps",
            ),
        ],
    )
    page.append(
        "<aside><b>Can a local procedure remove a model response?</b><p>Each sequence starts with a tool selection. We count later responses that request the next tool. Removing all such responses would be an optimistic scenario. It assumes no added cost or loss of quality.</p></aside>"
    )
    page.append(
        table(
            "API-equivalent cost by scope",
            ["Overlapping sets", "Responses", "Priced", "Associated cost"],
            [[k, v["responses"], v["priced"], dollars(v["usd"])] for k, v in scope.items()],
        )
    )
    page.append(
        "<p>Each scope counts a response once even if windows overlap. These are token-based estimates. No subscription savings or safe substitutions have been established.</p>"
    )
    thresholds = list(data["diagnostics"][0]["at_least"])
    page.append(
        table(
            "Cross-session similarity",
            ["Steps", "Recurring", "Described", "Comparable", *["≥ " + t for t in thresholds]],
            [
                [
                    str(r["length"]),
                    r["recurring"],
                    r["described"],
                    r["comparable"],
                    *r["at_least"].values(),
                ]
                for r in data["diagnostics"]
            ],
        )
    )
    page.append(
        f"<p>The threshold columns count occurrences with a match in another session. The operation and risk must agree at every position. The selected threshold is {data['threshold']} for {data['encoder']['model']}. Only recorded Bash descriptions supply wording. One step alone has no internal response to remove.</p>"
    )
    rows = []
    for label, k in [
        ("Previous operation and tool status vs global mode", "prediction"),
        ("Nearest description vs same-operation mode", "retrieval"),
        ("Nearest at threshold vs same-operation mode", "selective"),
    ]:
        r = data[k]
        n = r.get("scored", 0)
        rows.append(
            [label, n, percentage(r.get("correct", 0), n), percentage(r.get("baseline", 0), n)]
        )
    page.append(
        table(
            "Predicting the next action in another session",
            ["Comparison", "Scored", "Prediction", "Simple baseline"],
            rows,
        )
    )
    page.append(
        "<p>Each row compares predictions on the same cases, excluding their own session. The last row abstains below the threshold. Predicting a broad tool family leaves arguments and task correctness untested.</p>"
    )
    page.append(
        table(
            "Tool activity",
            [
                "Family",
                "Calls",
                "Solo",
                "Next responses",
                "Measured results",
                "Text bytes",
                "Nearby cost",
            ],
            [
                [
                    r["family"],
                    r["calls"],
                    r["solo"],
                    r["followups"],
                    r["measured_results"],
                    r["bytes"],
                    dollars(r["around_usd"]),
                ]
                for r in data["families"]
            ],
        )
    )
    page.append(
        "<p>Nearby cost counts solo tool issuers and their immediate follow-ups once per family. Rows can overlap. Result sizes are bytes of recorded text, not billed tokens. Test recognition is limited to known leading commands.</p>"
    )
    if data["patterns"]:
        page.append(
            table(
                "Repeated sequences",
                ["Operations", "Risk", "Occurrences", "Sessions", "Similar", "Internal cost"],
                [
                    [
                        r["operations"],
                        r["risk"],
                        r["occurrences"],
                        r["sessions"],
                        r["similar"],
                        dollars(r["internal_usd"]),
                    ]
                    for r in data["patterns"][:15]
                ],
            )
        )
    page.append(
        "<footer>Full results in subflows.json, families.csv, single_actions.csv and patterns.csv. Aggregates only. No historical commands executed.</footer></main></body></html>"
    )
    (output / "report.html").write_text("\n".join(page), encoding="utf-8")


def run(source, split, model, output):
    files = discovery_files(source, split)
    streams, prompts = timelines(files)
    if not prompts:
        raise ValueError("no attributable human prompts")
    encoder = BGEEncoder("cpu") if model == "bge" else Lexical()
    threshold = 0.90 if model == "bge" else 0.75
    data = analyze(streams, encoder, threshold)
    data.update(
        version=1,
        encoder=encoder.metadata,
        threshold=threshold,
        split_sha256=digest(split),
        prompts=prompts,
        sessions=len({s.session for stream in streams for s in stream}),
        rates_per_million={OPUS: RATES},
    )
    save(data, output)
    return data
