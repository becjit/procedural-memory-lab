"""Local Claude Code inventory. Only aggregate metadata leaves this module."""

import csv
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from html import escape

from .report import page_header

# Never expose arbitrary tool names (for example, project-specific MCP servers).
LOOKUPS = {"Read", "Grep", "Glob"}
TOOLS = LOOKUPS | {
    "Bash",
    "Write",
    "Edit",
    "MultiEdit",
    "WebSearch",
    "WebFetch",
    "Agent",
    "Task",
    "ToolSearch",
    "Skill",
    "TaskStop",
    "AskUserQuestion",
    "NotebookEdit",
    "TodoWrite",
    "EnterPlanMode",
    "ExitPlanMode",
    "TaskCreate",
    "TaskGet",
    "TaskList",
    "TaskUpdate",
}
TOKENS = ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
HIDDEN = ("isMeta", "isCompactSummary", "isVisibleInTranscriptOnly", "isVirtual", "isReplay")


@dataclass
class Turn:
    session: str
    usage: Counter = field(default_factory=Counter)
    tools: dict = field(default_factory=dict)


def totals(turns):
    result = Counter()
    for turn in turns:
        result.update(turn.usage)
    return {"prompts": len(turns), "sessions": len({t.session for t in turns}), **result}


def transcripts(source):
    if source.is_symlink():
        raise ValueError("symlinks are unsupported")
    if source.is_file():
        yield source, False
        return
    for path in sorted(source.rglob("*.jsonl")):
        parts = path.relative_to(source).parts
        if len(parts) > 4 or path.is_symlink() or not path.is_file():
            continue
        side = "subagents" in parts[:-1] or path.name.startswith("agent-")
        if len(parts) <= 2 or side:
            yield path, side


def read_sessions(files, observe=None, timeline=None):
    counts, models, tool_counts = Counter(), Counter(), Counter()
    usage = {"main": Counter(), "subagents": Counter()}
    dates, sessions, seen_events, receipts, responses = set(), set(), set(), {}, {}
    prompted = {}
    for path, side_file in files:
        counts["subagent_files" if side_file else "main_files"] += 1
        active = {}
        with path.open("rb") as stream:
            for line in stream:
                if not line.strip():
                    continue
                event = json.loads(line)
                role = event.get("type")
                if role not in ("assistant", "user"):
                    continue
                sid = event.get("sessionId")
                if not sid:
                    counts["missing_session"] += 1
                    continue
                side = side_file or event.get("isSidechain")
                if not side:
                    sessions.add(sid)
                uid = event.get("uuid")
                if uid:
                    if (sid, uid) in seen_events:
                        counts["duplicate_events"] += 1
                        continue
                    seen_events.add((sid, uid))
                stamp = (event.get("timestamp") or "")[:10]
                if re.fullmatch(r"\d{4}-\d{2}-\d{2}", stamp):
                    dates.add(stamp)
                msg = event.get("message") or {}
                blocks = msg.get("content")
                blocks = blocks if isinstance(blocks, list) else []
                if role == "user":
                    if side:
                        continue
                    results = [b for b in blocks if b.get("type") == "tool_result"]
                    if results:
                        for b in results:
                            if b.get("tool_use_id"):
                                key = (sid, b["tool_use_id"])
                                receipts[key] = receipts.get(key, True) and not b.get("is_error")
                                if timeline and sid in active:
                                    timeline(active[sid], "result", b)
                        continue
                    if timeline and sid in active:
                        timeline(active[sid], "break", None)
                    if any(event.get(flag) for flag in HIDDEN):
                        continue
                    pid = event.get("promptId")
                    origin = event.get("origin") or {}
                    kind = origin.get("kind") if isinstance(origin, dict) else origin
                    if kind == "human" and (pid or uid):
                        key = (sid, pid or uid)
                        active[sid] = prompted.setdefault(key, Turn(sid))
                        if observe:
                            observe(active[sid], "prompt", msg)
                    elif kind or not pid or prompted.get((sid, pid)) is not active.get(sid):
                        active.pop(sid, None)
                        counts["other_boundaries"] += 1
                    continue

                model = msg.get("model") or ""
                if model == "<synthetic>" or event.get("isApiErrorMessage"):
                    counts["synthetic_or_error_events"] += 1
                    if timeline and not side and sid in active:
                        timeline(active[sid], "break", None)
                    continue
                turn = None if side else active.get(sid)
                response = msg.get("id") or event.get("requestId")
                if not response:
                    counts["missing_response_id"] += 1
                    if timeline and turn:
                        timeline(turn, "break", None)
                    continue
                raw = msg.get("usage") or {}
                meter = {k: raw[k] for k in TOKENS if type(raw.get(k)) is int and raw[k] >= 0}
                if response in responses:
                    if responses[response] != meter:
                        raise ValueError("conflicting response usage")
                    counts["repeated_response_blocks"] += 1
                else:
                    responses[response] = meter.copy()
                    models[
                        model
                        if re.fullmatch(r"claude-(opus|sonnet|haiku)-[0-9-]+", model)
                        else "Other"
                    ] += 1
                    meter["responses"] = 1
                    if len(meter) < len(TOKENS) + 1:
                        meter["incomplete_usage"] = 1
                    usage["subagents" if side else "main"].update(meter)
                    if turn:
                        turn.usage.update(meter)
                        if observe:
                            observe(turn, "usage", msg)
                if turn:
                    if timeline:
                        timeline(turn, "block", (response, msg))
                    for b in blocks:
                        if b.get("type") == "tool_use":
                            name = b.get("name")
                            key = (sid, b.get("id"))
                            if not key[1]:
                                raise ValueError("missing tool id")
                            if observe and key not in turn.tools:
                                observe(turn, "tool", b)
                            turn.tools[key] = name if name in TOOLS else "Other"

    if not sessions or not usage["main"]:
        raise ValueError("no Claude Code main session records")
    for turn in prompted.values():
        tool_counts.update(turn.tools.values())
        turn.usage["tool_calls"] = len(turn.tools)
        turn.usage["tool_errors"] = sum(receipts.get(key) is False for key in turn.tools)
        turn.usage["missing_results"] = sum(key not in receipts for key in turn.tools)
    return prompted, sessions, counts, models, dates, usage, tool_counts


def inventory(source, minimum=2):
    prompted, sessions, counts, models, dates, usage, tool_counts = read_sessions(
        transcripts(source)
    )
    groups = defaultdict(list)
    for turn in prompted.values():
        groups[tuple(turn.tools.values())].append(turn)
    repeated, lookups, shell, patterns = [], [], [], []
    for seq, turns in groups.items():
        if not seq or "Other" in seq or len({t.session for t in turns}) < minimum:
            continue
        repeated.extend(turns)
        if "Bash" in seq:
            shell.extend(turns)
        if set(seq) <= LOOKUPS:
            lookups.extend(
                t for t in turns if not t.usage["tool_errors"] and not t.usage["missing_results"]
            )
        patterns.append({"sequence": " → ".join(seq), **totals(turns)})
    patterns.sort(key=lambda x: (-x.get("output_tokens", 0), x["sequence"]))
    return {
        "metadata_only": True,
        "minimum_sessions": minimum,
        "start": min(dates, default=None),
        "end": max(dates, default=None),
        "session_count": len(sessions),
        "counts": counts,
        "models": models,
        "usage": usage,
        "tool_counts": tool_counts,
        "patterns": patterns,
        "human": totals(list(prompted.values())),
        "with_tools": totals([t for t in prompted.values() if t.tools]),
        "recurring": totals(repeated),
        "includes_shell": totals(shell),
        "lookup_only": totals(lookups),
    }


def table(title, headings, rows):
    parts = [f'<h2>{escape(title)}</h2><article><div class="scroll"><table><thead><tr>']
    parts.extend(f"<th>{escape(label)}</th>" for label in headings)
    parts.append("</tr></thead><tbody>")
    for name, *values in rows:
        parts.append(f'<tr><th scope="row">{escape(name)}</th>')
        parts.extend(
            f"<td>{v:,}</td>" if isinstance(v, int) else f"<td>{escape(v or '—')}</td>"
            for v in values
        )
        parts.append("</tr>")
    parts.append("</tbody></table></div></article>")
    return "".join(parts)


def save_inventory(data, path):
    path.mkdir(mode=0o700, parents=True, exist_ok=False)
    (path / "inventory.json").write_text(
        json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    fields = [
        "sequence",
        "sessions",
        "prompts",
        "responses",
        "tool_calls",
        "tool_errors",
        "missing_results",
        *TOKENS,
        "incomplete_usage",
    ]
    with (path / "patterns.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(data["patterns"])
    human, recurring = data["human"], data["recurring"]
    usage = data["usage"]
    metrics = [
        (
            "Main sessions",
            str(data["session_count"]),
            f"{data['counts']['subagent_files']} subagent files separate",
        ),
        ("Human prompts", f"{human['prompts']:,}", "Explicit human origin"),
        ("Model responses", f"{usage['main']['responses']:,}", "Main sessions only"),
        (
            "Recurring sequences",
            str(len(data["patterns"])),
            f"At least {data['minimum_sessions']} sessions each",
        ),
    ]
    label = "Local metadata only"
    if data["start"]:
        label += f" · {data['start']} to {data['end']}"
    lines = page_header("Claude Code inventory", label, metrics)
    text = [
        (
            f"{recurring['prompts']:,} of {human['prompts']:,} human prompts had recurring tool sequences. "
            f"{data['includes_shell']['prompts']:,} of those included Bash."
        ),
        "Identical tool names can hide different commands and intentions. No savings have been established.",
    ]
    if not human["prompts"]:
        text.append(
            "No prompts carried explicit human attribution. Sequence analysis is unavailable."
        )
    if human.get("incomplete_usage"):
        text.append(
            "Some model responses lack usage fields. Token totals cover recorded values only."
        )
    if human.get("output_tokens") and recurring.get("output_tokens") is not None:
        text.append(
            f"Recurring sequences account for {recurring['output_tokens']:,} of "
            f"{human['output_tokens']:,} recorded output tokens attributed to human prompts "
            f"({recurring['output_tokens'] / human['output_tokens']:.2%})."
        )
    lines.append("<aside>" + "".join(f"<p>{escape(line)}</p>" for line in text) + "</aside>")
    measures = ["prompts", "responses", "tool_calls", "tool_errors", "output_tokens"]
    columns = ["Prompts", "Responses", "Tool calls", "Tool errors", "Output tokens"]
    groups = [
        ("All human prompts", human),
        ("With tools", data["with_tools"]),
        ("Recurring", recurring),
        ("Recurring with Bash", data["includes_shell"]),
        ("Recurring successful lookup tools only", data["lookup_only"]),
    ]
    lines.append(
        table(
            "Human prompt breakdown",
            ["Overlapping sets", *columns],
            [[label, *(stats.get(k) for k in measures)] for label, stats in groups],
        )
    )
    lines.append(
        "<p>Lookup tools include only Read, Grep and Glob with matching results and no recorded tool errors. Task correctness and authorization remain unknown.</p>"
    )
    lines.append(
        table(
            "Recorded model usage",
            ["Scope", "Responses", "Input", "Output", "Cache writes", "Cache reads"],
            [
                [label, *(stats.get(k) for k in ("responses", *TOKENS))]
                for label, stats in [
                    ("All main sessions", usage["main"]),
                    ("Human prompts within main sessions", human),
                    ("Subagents", usage["subagents"]),
                ]
            ],
        )
    )
    lines.append(
        "<p>Token categories are reported separately. Responses count distinct saved model messages. Actual API attempts and billed costs are unknown.</p>"
    )
    if data["patterns"]:
        lines.append(
            table(
                "Recurring tool sequences by output tokens",
                ["Sequence", "Sessions", *columns],
                [
                    [r["sequence"], r["sessions"], *(r.get(k) for k in measures)]
                    for r in data["patterns"][:15]
                ],
            )
        )
    lines.append(
        "<footer>Full aggregate data in inventory.json and patterns.csv. No prompt text, commands, arguments, file paths or tool outputs are included.</footer></main></body></html>"
    )
    (path / "report.html").write_text("\n".join(lines), encoding="utf-8")
    return "\n".join(text)
