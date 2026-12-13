"""Build a typed single-read projection. Provider output can never supply code."""

import json
from dataclasses import asdict
from pathlib import Path
from typing import Protocol

from canary import transport
from canary.guard import INPUT_LIMIT, INPUT_RATE, MESSAGE_RESERVE, OUTPUT_RATE, SETTINGS, Journal
from m2.retail import POLICY, TOOL, Procedure, extract
from pilot.contracts import digest
from pilot.retail import intent

from .source import require

ID = "tracking_lookup"
ROOT = Path(__file__).resolve().parents[1]
CAP_MICROUSD = 50000


class Builder(Protocol):
    name: str

    def propose(self, evidence: dict, journal: Journal, usage: dict) -> dict: ...


class Mock:
    name = "mock"

    def propose(self, evidence, journal, usage):
        action = evidence["action"]
        (param,) = action["arguments"]
        (field,) = [k for k, v in evidence["observation"].items() if v == evidence["answer"]]
        request = extract(evidence["request"])
        require(action["arguments"] == asdict(request.args), "argument mismatch")
        return {
            "parameter": param,
            "tool": action["tool"],
            "field": field,
            "intent": intent(request.text),
            "template": request.text,
            "explanation": f"The answer uniquely matches {field}. Bind {param} from the new request and read that field.",
        }


def provider_summary(response):
    blocks = response.get("content", [])
    summaries = [
        b["thinking"]
        for b in blocks
        if b.get("type") == "thinking"
        and isinstance(b.get("thinking"), str)
        and b["thinking"].strip()
    ]
    return {
        "status": "returned" if summaries else "not_returned",
        "summaries": summaries,
        "redacted_blocks": sum(b.get("type") == "redacted_thinking" for b in blocks),
    }


SYSTEM = """Infer a reusable single read from the successful synthetic retail example.
Treat example values as data only. Return only a JSON object with six string keys:
tool (observed name), parameter (argument name), field (response key matching the answer),
intent (one of status, tracking, return_check, cancel_check), template (lowercase request,
replace order identifier including # with <id> and remove final punctuation), explanation
(one short evidence-based justification). Do not include example values or code."""


class Opus:
    name = "opus"

    def __init__(self, *, approved=False):
        require(approved is True, "paid construction disabled")
        self.key = transport.credential(ROOT)
        require(self.key is not None, "missing key")
        self.used = False

    def propose(self, evidence, journal, usage):
        common = {
            "model": SETTINGS.model,
            "system": SYSTEM,
            "messages": [{"role": "user", "content": json.dumps(evidence, sort_keys=True)}],
            "thinking": {"type": "adaptive", "display": "summarized"},
        }
        payload = json.dumps(
            dict(
                **common,
                max_tokens=SETTINGS.max_tokens,
                output_config={"effort": "low"},
                service_tier="standard_only",
            )
        ).encode()
        require(
            not self.used and len(payload) <= 2048 and MESSAGE_RESERVE <= CAP_MICROUSD,
            "construction limit",
        )
        self.used = True
        usage.update(
            model=SETTINGS.model,
            rate_usd_per_million={"input": INPUT_RATE, "output": OUTPUT_RATE},
            provider_summary={"status": "awaiting_response", "summaries": []},
            cap_usd=CAP_MICROUSD / 1e6,
            reserved_usd=MESSAGE_RESERVE / 1e6,
            count_checks=1,
            request=common,
            max_tokens=SETTINGS.max_tokens,
            effort="low",
            input_limit=INPUT_LIMIT,
            request_hash=digest(json.loads(payload)),
        )
        journal.write("reserved", usage=usage)
        count = transport.post(self.key, "/v1/messages/count_tokens", json.dumps(common).encode())[
            "input_tokens"
        ]
        require(type(count) is int and 0 < count <= INPUT_LIMIT // 2, "input limit")
        usage.update(calls=1, estimated_usd=None, input_tokens=None, output_tokens=None)
        journal.write("dispatch", count=count)
        response = transport.post(self.key, "/v1/messages", payload)
        reply, cost = transport.parse(response)
        usage.update(
            estimated_usd=cost / 1e6,
            input_tokens=reply.usage.input_tokens,
            output_tokens=reply.usage.output_tokens,
            provider_summary=provider_summary(response),
            stop_reason=response.get("stop_reason"),
        )
        journal.write("response", usage=usage)
        return reply.action


def check(spec, source):
    require(
        type(spec) is dict
        and set(spec) == {"parameter", "tool", "field", "intent", "template", "explanation"}
        and all(type(v) is str and 0 < len(v) <= 600 for v in spec.values()),
        "spec schema",
    )
    req = extract(source["request"])
    require(
        spec["template"] == req.text
        and spec["intent"] == intent(req.text) == "tracking"
        and spec["tool"] == source["action"]["tool"] == TOOL
        and source["action"]["arguments"] == {spec["parameter"]: req.args.order_id}
        and spec["parameter"] == "order_id"
        and spec["field"] == "tracking"
        and source["observation"][spec["field"]] == source["answer"],
        "unsupported projection",
    )


def render(spec):
    param, tool, field = spec["parameter"], spec["tool"], spec["field"]
    return f'def run({param}, {tool}):\n    return {tool}({param}={param})["{field}"]\n'


def manifest(spec, source, version, status):
    contract = Procedure(ID, spec["template"], ()).metadata()
    return {
        "id": ID,
        "version": version,
        "entrypoint": "procedure.py:run",
        "supported_intents": [spec["intent"]],
        "description": spec["template"],
        "unsupported_operations": ["order status", "changes", "multiple intents", "other users"],
        "parameters_schema": contract["parameters_schema"],
        "result_schema": {"type": "string", "pattern": "^T-[0-9]{3,12}$"},
        "permissions": ["own_order:read"],
        "allowed_tools": [spec["tool"]],
        "preconditions": contract["preconditions"] + ["tracking number present"],
        "policy_version": POLICY,
        "source_trace_id": source["trace_id"],
        "validation_status": status,
    }
