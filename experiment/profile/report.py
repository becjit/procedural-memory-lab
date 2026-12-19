"""Local, deterministic views over the same aggregate evidence."""

import csv
import json
from html import escape
from pathlib import Path

STAGES = {
    "review": "Review",
    "collect": "Collect evidence",
    "exclude": "Exclude",
    "one_session": "Check repetition",
    "rare": "Low frequency",
    "check_contract": "Check permissions",
}
KINDS = ("reported", "estimated", "synthetic", "unspecified")


def spend(item):
    return (
        " / ".join(f"{kind} ${part['usd']:.8g}" for kind, part in item["costs"].items())
        or "Unknown"
    )


def breakdown(item):
    parts = []
    for kind, share in item["cost_shares"].items():
        pct = share["percent"]
        ratio = f"{pct:.2f}%" if pct is not None else "percentage undefined"
        parts.append(
            f"${item['costs'][kind]['usd']:.8g} of ${share['total_usd']:.8g} {kind} ({ratio})"
        )
    return " / ".join(parts) or "Unknown"


def calls(item):
    n = item["totals"]["model_calls"]
    covered = item["coverage"]["model_calls"]
    if n is None:
        return "Unknown"
    return str(n) if covered == item["rows"] else f"{n} from {covered}/{item['rows']} requests"


def overview(profile):
    info = profile["overall"]
    n, cov = info["rows"], info["coverage"]
    sessions = "session" if info["sessions"] == 1 else "sessions"
    requests = "request" if n == 1 else "requests"
    metrics = [
        ("Requests", str(n), f"{info['sessions']} known {sessions}"),
        (
            "Model calls",
            str(info["totals"]["model_calls"]) if cov["model_calls"] else "Unknown",
            f"Counts for {cov['model_calls']} of {n} {requests}",
        ),
        ("Recorded cost", spend(info), f"Prices for {cov['cost_usd']} of {n} {requests}"),
    ]
    if "workflows" in profile:
        metrics.append(
            (
                "Recurring workflows",
                str(profile["recurring_sequences"]),
                f"At least {profile['settings']['minimum']} requests each",
            )
        )
    return metrics


def recommendation(profile):
    if "workflows" not in profile:
        return "Inspect the gaps below before grouping workflows with analyze."
    review = profile["review_evidence"]
    if not review["rows"]:
        if not profile["workflows"]:
            return "No identifiable tool sequences. Check the tool names and field mapping."
        return "No workflow meets the manual review criteria. See the next checks below."
    first = next(w for w in profile["workflows"] if w["stage"] == "review")
    name = " → ".join(first["tools"])
    count = profile["review_sequences"]
    noun = "workflow" if count == 1 else "workflows"
    return (
        f"Start with {name}. The review list covers {review['rows']} of "
        f"{profile['overall']['rows']} requests across {count} {noun}. "
        f"These requests account for {calls(review)} model calls. "
        f"Recorded cost — {breakdown(review)}."
    )


def caveats(profile):
    info = profile["overall"]
    if info["costs"]:
        yield "No savings have been established. Costs include failures and omit unpriced requests."
        yield "Each percentage uses the total recorded cost of the same kind across the full export."
    else:
        yield "No savings estimate is available. The export contains no usable prices."
    if "gemini_cli" in profile["manifest"]["formats"]:
        yield "Gemini CLI tool counts do not tell us how many model calls were made."
        if profile["manifest"]["skipped"].get("gemini_tool_error"):
            yield "A tool reported an error. A completed CLI run can still contain a failed lookup."
        if (
            not profile["manifest"]["metadata_only"]
            and info["coverage"]["sequence"]
            and not info["coverage"]["observation"]
        ):
            yield "Replay needs tool outputs. No complete successful observations were found."
    for field in ("input_tokens", "output_tokens"):
        value = info["totals"][field]
        if value is not None:
            yield (
                f"{field.replace('_', ' ').capitalize()} — {value:,} "
                f"across {info['coverage'][field]}/{info['rows']} requests."
            )


def notes(profile):
    manifest = profile["manifest"]
    lines = ["Formats — " + ", ".join(f"{k} ({v})" for k, v in sorted(manifest["formats"].items()))]
    if manifest["skipped"]:
        lines.append(
            "Skipped records and import warnings — "
            + ", ".join(f"{k} ({v})" for k, v in sorted(manifest["skipped"].items()))
        )
    if "settings" in profile:
        settings = profile["settings"]
        if settings["encoder"]:
            lines.append(
                f"Text grouping uses {settings['encoder']['model']} at cosine threshold "
                f"{settings['threshold']}. Similar wording can hide different intents."
            )
            lines.append(
                "Examples use a limited vocabulary and may omit context."
                if settings["examples"]
                else "Run again with --examples to include masked wording samples."
            )
        else:
            lines.append("Metadata only. Text grouping and content checks are disabled.")
    return lines


def evidence(profile):
    info = profile["overall"]
    for field, count in info["coverage"].items():
        value = "Masked" if field in profile.get("masked_fields", []) else f"{count}/{info['rows']}"
        yield field.replace("_", " ").capitalize(), value


def groups(item):
    return item.get("clusters", {}).get("details", [])


def row(item):
    return (
        str(item["rows"]),
        calls(item),
        f"{item['coverage']['cost_usd']}/{item['rows']}",
        breakdown(item),
    )


def label(group):
    return group["label"] + (" · " + group["example"] if group.get("example") else "")


def markdown(profile):
    lines = ["# Agent workload profile", ""]
    for title, value, detail in overview(profile):
        lines.append(f"- **{title}** — {value} ({detail})")
    lines += ["", recommendation(profile), "", *caveats(profile), ""]
    if profile.get("workflows"):
        lines += ["## Workflows by frequency", ""]
        for item in profile["workflows"]:
            lines += [
                "### `" + " → ".join(item["tools"]) + "`",
                "",
                f"**{STAGES[item['stage']]}** — {item['action']}",
                "",
                "Group | Requests | Model calls | Priced requests | Cost vs. export total",
                "--- | ---: | ---: | ---: | ---",
                "All requests | " + " | ".join(row(item)),
            ]
            lines.extend(label(g) + " | " + " | ".join(row(g)) for g in groups(item))
            lines.append("")
    lines += ["## Evidence coverage", "", "Field | Requests", "--- | ---:"]
    lines.extend(f"{field} | {value}" for field, value in evidence(profile))
    lines += ["", *notes(profile), ""]
    return "\n".join(lines)


def page_header(heading, source, metrics):
    style = Path(__file__).with_name("report.css").read_text(encoding="utf-8")
    parts = [
        f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>{escape(heading)} · Procedural Memory Lab</title>
<style>{style}</style></head><body><main>
<header><b>Procedural Memory Lab</b><span>{escape(source)}</span></header>
<h1>{escape(heading)}</h1><div class="metrics">"""
    ]
    for title, value, detail in metrics:
        parts.append(
            f"<div>{escape(title)}<strong>{escape(value)}</strong><small>{escape(detail)}</small></div>"
        )
    parts.append("</div>")
    return parts


def html(profile):
    source = "Synthetic demo" if profile["manifest"].get("demo") else "Local export"
    parts = page_header("Agent workload profile", source, overview(profile))
    parts.append(f"<aside><b>{escape(recommendation(profile))}</b>")
    parts.extend(f"<p>{escape(line)}</p>" for line in caveats(profile))
    parts.append("</aside>")
    if profile.get("workflows"):
        parts.append("<h2>Workflows by frequency</h2>")
        for item in profile["workflows"]:
            title = escape(" → ".join(item["tools"]))
            action = escape(item["action"])
            parts.append(f"""<article><div class="headline"><h3>{title}</h3>
                <span class="{item["stage"]}">{STAGES[item["stage"]]}</span></div>
                <p>{action}</p><div class="scroll"><table>
                <thead><tr><th>Group</th><th>Requests</th><th>Model calls</th>
                <th>Priced requests</th><th>Cost vs. export total</th></tr></thead><tbody>""")
            for entry in [item, *groups(item)]:
                title = "All requests" if entry is item else label(entry)
                parts.append(f'<tr><th scope="row">{escape(title)}</th>')
                parts.extend(f"<td>{escape(value)}</td>" for value in row(entry))
                parts.append("</tr>")
            parts.append("</tbody></table></div></article>")
    parts.append("<details open><summary>Evidence coverage</summary><dl>")
    for field, ratio in evidence(profile):
        parts.append(f"<div><dt>{escape(field)}</dt><dd>{escape(ratio)}</dd></div>")
    parts.append("</dl></details><footer>")
    parts.extend(f"<p>{escape(line)}</p>" for line in notes(profile))
    parts.append("</footer></main></body></html>")
    return "\n".join(parts)


def write_csv(profile, path, by_group):
    stage, action = ("workflow_stage", "workflow_next_step") if by_group else ("stage", "next_step")
    fields = [
        "sequence",
        "group",
        "requests",
        "sessions_seen",
        "success_status",
        "calls_known",
        "requests_with_call_count",
        "cost_rows",
        "associated_usd",
        "clusters",
        stage,
        action,
    ]
    for kind in KINDS:
        fields.extend([kind + "_usd", kind + "_export_usd", kind + "_percent"])
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for workflow in profile["workflows"]:
            for item in groups(workflow) if by_group else [workflow]:
                values = {
                    "sequence": " → ".join(workflow["tools"]),
                    "group": label(item) if by_group else "",
                    "requests": item["rows"],
                    "sessions_seen": item["sessions"],
                    "success_status": item["statuses"].get("success", 0),
                    "calls_known": item["totals"]["model_calls"],
                    "requests_with_call_count": item["coverage"]["model_calls"],
                    "cost_rows": item["coverage"]["cost_usd"],
                    "associated_usd": spend(item),
                    "clusters": ", ".join(map(str, item.get("clusters", {}).get("sizes", []))),
                    stage: workflow["stage"],
                    action: workflow["action"],
                }
                for kind, share in item["cost_shares"].items():
                    values[kind + "_usd"] = item["costs"][kind]["usd"]
                    values[kind + "_export_usd"] = share["total_usd"]
                    values[kind + "_percent"] = share["percent"]
                writer.writerow(values)


def save(profile, path):
    path.mkdir(mode=0o700, parents=True, exist_ok=False)
    (path / "profile.json").write_text(
        json.dumps(profile, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    report = markdown(profile)
    (path / "report.md").write_text(report, encoding="utf-8")
    (path / "report.html").write_text(html(profile), encoding="utf-8")
    if "workflows" in profile:
        write_csv(profile, path / "workflows.csv", False)
        if profile["settings"]["encoder"]:
            write_csv(profile, path / "clusters.csv", True)
    return report
