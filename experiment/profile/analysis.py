"""Describe observed patterns without grading, learning or executing them."""

import math
import re
from collections import Counter, defaultdict
from decimal import Decimal
from statistics import median

from semantic.encoders import BGEEncoder, Lexical

EVIDENCE = (
    "request_id",
    "session_id",
    "request",
    "arguments",
    "observation",
    "answer",
    "authorization",
    "policy_version",
    "provider",
    "model",
)
METERS = ("model_calls", "input_tokens", "output_tokens", "cost_usd", "latency_ms")
HIDDEN = {"request", "arguments", "observation", "answer"}
MAX_CENTERS = 64


def summary(records):
    rows = len(records)
    coverage = {key: sum(key in r.present for r in records) for key in EVIDENCE}
    coverage.update({key: sum(getattr(r, key) is not None for r in records) for key in METERS})
    coverage["sequence"] = sum(bool(r.sequence) for r in records)
    coverage["explicit_no_tools"] = sum(r.sequence == () for r in records)
    coverage["read_only_declared"] = sum(r.read_only is not None for r in records)
    costs = {}
    for kind in sorted({r.cost_kind for r in records if r.cost_usd is not None}):
        prices = [r.cost_usd for r in records if r.cost_kind == kind and r.cost_usd is not None]
        costs[kind] = {
            "rows": len(prices),
            "usd": float(sum(Decimal(str(price)) for price in prices)),
        }
    times = sorted(r.latency_ms for r in records if r.latency_ms is not None)
    return {
        "rows": rows,
        "sessions": len({r.session for r in records if r.session}),
        "statuses": dict(Counter(r.status for r in records)),
        "coverage": coverage,
        "totals": {
            key: sum(getattr(r, key) or 0 for r in records) if coverage[key] else None
            for key in ("model_calls", "input_tokens", "output_tokens")
        },
        "costs": costs,
        "p50_ms": median(times) if times else None,
        "p95_ms": times[math.ceil(0.95 * len(times)) - 1] if times else None,
    }


def signature(text):
    # Mask variable identifiers before comparing wording. Never serialize the text.
    text = re.sub(r"https?://\S+|\S+@\S+|\b\w*\d\w*\b", " ", text.casefold())
    return " ".join(re.findall(r"[^\W\d_]+", text))


_VOCABULARY = """
a an and are can cancel change check code confirm could current date days delivery did do
does estimate find flight for from get give has help how i id in is it item know last me
my need number of on order package parcel please price refund request reservation return
send shipment shipped show status stock the this ticket time to track tracking update use
want what when where will with would you
"""
SAFE_WORDS = frozenset(_VOCABULARY.split())


def masked_example(text):
    """Render a bounded template from a fixed vocabulary, never arbitrary user terms."""
    words = []
    for token in text.casefold().split()[:24]:
        word = token.strip(".,?!")
        if re.fullmatch(r"#\w*\d\w*", word):
            word = "[id]"
        elif word not in SAFE_WORDS:
            word = "[…]"
        if word != "[…]" or words[-1:] != [word]:
            words.append(word)
    return " ".join(words) if any(w in SAFE_WORDS for w in words) else None


def economics(records, overall):
    """Use the whole export as denominator and keep different price sources separate."""
    stats = summary(records)
    shares = {}
    for kind, value in stats["costs"].items():
        total = overall["costs"][kind]["usd"]
        shares[kind] = {
            "total_usd": total,
            "percent": round(100 * value["usd"] / total, 2) if total else None,
        }
    return {**stats, "cost_shares": shares}


def wording_groups(records, encoder, threshold, examples=False, *, limit=None):
    """Greedy assignment to fixed representatives. Bound work for dissimilar texts."""
    limit = MAX_CENTERS if limit is None else limit
    phrases = defaultdict(list)
    for record in records:
        phrases[signature(record.text) if record.text else ""].append(record)
    missing = phrases.pop("", [])
    centers, groups, templates, unassigned = [], [], [], []
    for text, matches in sorted(phrases.items(), key=lambda item: (-len(item[1]), item[0])):
        vec = encoder.encode(text)
        score, idx = max(
            ((sum(a * b for a, b in zip(vec, c, strict=True)), i) for i, c in enumerate(centers)),
            default=(-1, 0),
        )
        if score >= threshold:
            groups[idx].extend(matches)
        elif len(centers) < limit:
            centers.append(vec)
            groups.append(matches)
            if examples:
                templates.append(min(masked_example(r.text) or "" for r in matches))
        else:
            unassigned.extend(matches)
    return groups, templates, missing, unassigned


def clusters(records, encoder, threshold, overall, examples):
    groups, templates, missing, unassigned = wording_groups(records, encoder, threshold, examples)
    details = []
    for index in sorted(range(len(groups)), key=lambda i: -len(groups[i])):
        item = economics(groups[index], overall)
        item["label"] = f"Group {len(details) + 1}"
        if examples and templates[index]:
            item["example"] = templates[index]
        details.append(item)
    sizes = [item["rows"] for item in details]
    for label, remaining in (("No usable text", missing), ("Group limit", unassigned)):
        if remaining:
            details.append({"label": label, **economics(remaining, overall)})
    return {
        "sizes": sizes,
        "details": details,
        "unassigned": len(unassigned),
        "without_text": len(missing),
    }


def review_evidence(record):
    return (
        record.status == "success"
        and record.model_calls
        and record.authorized
        and (HIDDEN | {"policy_version"}) <= record.present
    )


def assess(group, minimum):
    if any(r.read_only is False for r in group):
        return "exclude", "Mutation declared. Exclude from read-only evaluation."
    if len(group) < minimum:
        return "rare", "Collect more independent examples."
    if all(r.status in ("failed", "denied") or r.authorized is False for r in group):
        return "exclude", "Investigate failures or denials first."
    if len({r.session for r in group}) == 1 and group[0].session:
        return "one_session", "Verify repetition across sessions."
    if all(r.model_calls == 0 for r in group):
        return "exclude", "No recorded model calls to replace."
    if not all(r.read_only is True for r in group):
        return "check_contract", "Confirm that every tool is read-only."
    successful = [
        r for r in group if r.status == "success" and r.model_calls and r.authorized is not False
    ]
    if len(successful) < minimum:
        return "collect", "Collect successful agent executions with call counts."
    complete = [r for r in successful if HIDDEN <= r.present]
    if len(complete) < minimum:
        return "collect", "Check request, argument, observation and answer coverage."
    supported = list(filter(review_evidence, complete))
    if len(supported) < minimum:
        return "collect", "Obtain authorization and policy evidence."
    if len({r.session for r in supported if r.session}) < 2:
        return "collect", "Verify successful examples across independent sessions."
    return "review", "Check intent and permissions independently before shadow replay."


def next_step(item, masked):
    if item["stage"] == "review" and len(item.get("clusters", {}).get("sizes", [])) > 1:
        return "Check whether these groups need different answers. Verify access for each before replay."
    if item["stage"] == "collect":
        if masked:
            return "Content checks are disabled. Review an approved sample with tool results and answers."
        gaps = [
            key
            for key in (
                "request",
                "arguments",
                "observation",
                "answer",
                "authorization",
                "policy_version",
            )
            if item["coverage"][key] < item["rows"]
        ]
        if gaps:
            fields = ", ".join(key.replace("_", " ") for key in gaps)
            return f"Collect more complete records. Missing evidence includes {fields}."
    return item["action"]


def analyze(
    records, manifest, *, inspect=False, model="lexical", threshold=None, minimum=2, examples=False
):
    private = manifest["metadata_only"]
    if examples and (private or inspect):
        raise ValueError("examples require text analysis")
    result = {"schema_version": 1, "manifest": manifest, "overall": summary(records)}
    if private:
        result["masked_fields"] = sorted(HIDDEN)
    if inspect:
        return result
    encoder = None
    if not private:
        encoder = BGEEncoder("cpu") if model == "bge" else Lexical()
        if threshold is None:
            threshold = 0.90 if model == "bge" else 0.75
    result["settings"] = {
        "minimum": minimum,
        "encoder": encoder.metadata if encoder else None,
        "threshold": threshold if encoder else None,
        "max_centers": MAX_CENTERS,
        "examples": examples,
    }
    groups = defaultdict(list)
    for r in records:
        if r.sequence:
            groups[r.sequence].append(r)
    result["workflows"] = []
    review = []
    for sequence, group in sorted(groups.items(), key=lambda pair: (-len(pair[1]), pair[0])):
        stage, action = assess(group, minimum)
        item = economics(group, result["overall"])
        item.update(tools=list(sequence), stage=stage, action=action)
        if stage == "review":
            review.extend(filter(review_evidence, group))
        if encoder:
            item["clusters"] = clusters(group, encoder, threshold, result["overall"], examples)
        item["action"] = next_step(item, private)
        result["workflows"].append(item)
    result["review_evidence"] = economics(review, result["overall"])
    result["recurring_sequences"] = sum(len(g) >= minimum for g in groups.values())
    result["review_sequences"] = sum(w["stage"] == "review" for w in result["workflows"])
    return result
