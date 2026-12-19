"""Project local exports onto evidence fields. Never retain tool payloads or answers."""

import json
import re
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from . import gemini
from .otlp import otlp_rows

FIELDS = {
    "request_id",
    "session_id",
    "request",
    "tools",
    "answer",
    "status",
    "authorization",
    "policy_version",
    "model_calls",
    "input_tokens",
    "output_tokens",
    "latency_ms",
    "cost_usd",
    "cost_kind",
    "read_only",
    "provider",
    "model",
}
TOOL_FIELDS = {"tool_name": "name", "tool_arguments": "arguments", "tool_result": "observation"}
CONTENT_ATTRS = {
    "gen_ai.input.messages",
    "gen_ai.output.messages",
    "gen_ai.tool.call.arguments",
    "gen_ai.tool.call.result",
}


@dataclass(frozen=True)
class Record:
    sequence: tuple[str, ...] | None
    session: str | None
    text: str | None
    present: frozenset[str]
    status: str
    read_only: bool | None
    authorized: bool | None
    model_calls: int | None
    input_tokens: int | None
    output_tokens: int | None
    latency_ms: float | None
    cost_usd: float | None
    cost_kind: str


def present(x):
    if isinstance(x, str):
        return x.strip().lower() not in {"", "redacted", "[redacted]", "<redacted>", "***"}
    return x is not None and x != [] and x != {}


def identifier(x):
    if type(x) in (str, int) and present(x):
        return sha256(str(x).encode()).hexdigest()


def number(x, integer=False):
    if type(x) in (int, float) and 0 <= x < 2**53 and (not integer or int(x) == x):
        return int(x) if integer else x


def tool_name(tool):
    name = tool.get("name", tool.get("tool")) if isinstance(tool, dict) else tool
    if (
        isinstance(name, str)
        and present(name)
        and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.:-]{0,79}", name)
        and not name.lower().startswith(("ghp_", "github_pat_", "sk-", "bearer"))
    ):
        return name


def normalize(row, metadata_only):
    tools = row.get("tools")
    names = tuple(map(tool_name, tools)) if isinstance(tools, list) else None
    if names and not all(names):
        names = None
    evidence = {
        key
        for key in ("request_id", "session_id", "policy_version", "provider", "model")
        if identifier(row.get(key))
    }
    auth = row.get("authorization")
    if isinstance(auth, dict):
        auth = auth.get("allowed")
    if type(auth) is bool:
        evidence.add("authorization")
    text = None
    if not metadata_only:
        if isinstance(row.get("request"), str) and present(row["request"]):
            text = row["request"]
            evidence.add("request")
        if present(row.get("answer")):
            evidence.add("answer")
        for key in ("arguments", "observation"):
            if names and all(isinstance(t, dict) and present(t.get(key)) for t in tools):
                evidence.add(key)
    status = row.get("status")
    cost = row.get("cost_kind") or "reported"
    return Record(
        names,
        identifier(row.get("session_id")),
        text,
        frozenset(evidence),
        status if status in ("success", "failed", "denied") else "unknown",
        row.get("read_only") if type(row.get("read_only")) is bool else None,
        auth if type(auth) is bool else None,
        *(number(row.get(k), True) for k in ("model_calls", "input_tokens", "output_tokens")),
        number(row.get("latency_ms")),
        number(row.get("cost_usd")),
        cost if cost in ("reported", "estimated", "synthetic") else "unspecified",
    )


def field(obj, path):
    for key in path.split("."):
        if not isinstance(obj, dict):
            return None
        obj = obj.get(key)
    return obj


def mapped(row, mapping):
    out = {k: field(row, mapping.get(k, k)) for k in FIELDS}
    if isinstance(out["tools"], list):
        out["tools"] = [
            {k: field(t, mapping.get(src, k)) for src, k in TOOL_FIELDS.items()}
            if isinstance(t, dict)
            else t
            for t in out["tools"]
        ]
    return out


def canary(row):
    """One record per turn. Request and action hashes are not usable payloads."""
    for turn in row["turns"]:
        calls = turn.get("calls")
        route = turn.get("route") or {}
        tools = turn.get("tools")
        if not tools and route.get("execution_attempted"):
            tools = None  # local procedure lacks an explicit tool receipt
        out = {
            "session_id": row.get("task_id"),
            "provider": row.get("provider"),
            "policy_version": route.get("policy_version"),
            "tools": tools,
            "status": "failed"
            if turn.get("failure")
            else "success"
            if turn.get("answer") is not None
            else "unknown",
            "latency_ms": turn.get("latency_ms"),
            "answer": turn.get("answer"),
            "cost_kind": "estimated",
        }
        if isinstance(calls, list):
            out["model_calls"] = len(calls)
            for key in ("input_tokens", "output_tokens", "cost_usd"):
                amounts = [
                    number((c.get("usage") or {}).get(key), key != "cost_usd") for c in calls
                ]
                if None not in amounts:
                    out[key] = sum(amounts)
        yield out


def documents(raw, suffix):
    if suffix == ".jsonl":
        for line in raw.splitlines():
            if line.strip():
                yield json.loads(line)
    else:
        doc = json.loads(raw)
        yield from doc if isinstance(doc, list) else [doc]


def ingest(source: Path, mapping_path=None, metadata_only=False):
    mapping, manifest = {}, {"inputs": [], "metadata_only": metadata_only}
    if mapping_path:
        import yaml

        raw = mapping_path.read_bytes()
        manifest["mapping_sha256"] = sha256(raw).hexdigest()
        try:
            mapping = yaml.safe_load(raw)
        except yaml.YAMLError:
            raise ValueError("invalid mapping YAML") from None
        if isinstance(mapping, dict):
            mapping = mapping.get("mapping", mapping)
        if (
            not isinstance(mapping, dict)
            or not mapping
            or set(mapping) - FIELDS - TOOL_FIELDS.keys()
            or not all(isinstance(v, str) and v for v in mapping.values())
        ):
            raise ValueError("invalid mapping keys or paths")
    files = (
        [source]
        if source.is_file()
        else sorted(p for p in source.iterdir() if p.suffix in {".json", ".jsonl"} and p.is_file())
    )
    records, seen, spans = [], {}, {}
    counts, skipped = Counter(), Counter()

    def add(row, origin, key=None):
        if key is None:
            key = identifier(row.get("request_id"))
        if key:
            fingerprint = sha256(json.dumps(row, sort_keys=True).encode()).digest()
            if key in seen:
                if seen[key] != fingerprint:
                    raise ValueError("conflicting request ID")
                skipped["duplicate_request"] += 1
                return False
            seen[key] = fingerprint
        counts[origin] += 1
        records.append(normalize(row, metadata_only))
        return True

    def collect_spans(obj):
        for resource in obj["resourceSpans"]:
            for scope in resource.get("scopeSpans", []):
                for span in scope.get("spans", []):
                    trace, sid = span.get("traceId"), span.get("spanId")
                    if not identifier(trace) or not identifier(sid):
                        skipped["span_missing_id"] += 1
                        continue
                    if metadata_only:
                        span["attributes"] = [
                            a for a in span.get("attributes", []) if a["key"] not in CONTENT_ATTRS
                        ]
                    group = spans.setdefault(trace, {})
                    if sid in group:
                        if group[sid] != span:
                            raise ValueError("conflicting span ID")
                        skipped["duplicate_span"] += 1
                    group[sid] = span

    for index, path in enumerate(files, 1):
        if path.is_symlink() or (mapping_path and path.resolve() == mapping_path.resolve()):
            continue
        raw = path.read_bytes()
        manifest["inputs"].append(sha256(raw).hexdigest())
        try:
            events = documents(raw, path.suffix)
            for position, obj in enumerate(events):
                if not isinstance(obj, dict):
                    skipped["unrecognized_record"] += 1
                elif mapping:
                    row = mapped(obj, mapping)
                    if any(v is not None for v in row.values()):
                        add(row, "mapped")
                    else:
                        skipped["unmapped_record"] += 1
                elif obj.get("type") == "init" and "session_id" in obj:
                    if position:
                        raise ValueError("expected a separate file per Gemini CLI invocation")
                    warnings = Counter()
                    row = gemini.stream_request(obj, events, warnings, metadata_only)
                    # A session can resume. Keep its invocation key separate from request IDs.
                    key = ("gemini_cli", obj["session_id"], obj["timestamp"])
                    if row is None or add(row, "gemini_cli", key):
                        skipped.update(warnings)
                elif gemini.is_fragment(obj):
                    skipped["unattached_stream_event"] += 1
                elif "resourceSpans" in obj:
                    collect_spans(obj)
                elif isinstance(obj.get("turns"), list) and "task_id" in obj:
                    for row in canary(obj):
                        add(row, "canary")
                elif "turn" in obj and "strategy" in obj:
                    skipped["paired_benchmark_row"] += 1
                elif FIELDS.intersection(obj):
                    add(obj, "canonical")
                else:
                    skipped["unrecognized_record"] += 1
        except (AttributeError, TypeError, KeyError, json.JSONDecodeError, UnicodeError) as exc:
            raise ValueError(f"malformed input in file {index}") from exc
    for row in otlp_rows(spans, skipped):
        add(row, "otlp")
    if not records:
        raise ValueError("no recognized requests in JSON/JSONL input; check format or mapping")
    manifest.update(formats=dict(counts), skipped=dict(skipped))
    return records, manifest
