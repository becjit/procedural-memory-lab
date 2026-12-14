"""One spend ledger across embedding, serving and optional construction. No retries."""

import json
import math
import os
from decimal import Decimal
from http.client import HTTPConnection, HTTPSConnection
from time import perf_counter
from urllib.parse import urlsplit

from canary.guard import Journal
from learning.builder import SYSTEM, provider_summary
from learning.source import require
from pilot.contracts import Reply, Usage
from pilot.providers import Failed

from .config import amount

INPUT_LIMIT = 4096


def check_approval(plan, paid=False, approved=None, local=False):
    endpoints = plan.network()
    hosted = any(not a.local for a in endpoints)
    require(local == any(a.local for a in endpoints), "loopback servers require --allow-local-api")
    require(
        paid == hosted and (approved is not None) == hosted,
        "hosted requests require both paid flags",
    )
    if hosted:
        require(approved == amount(plan.max_usd), "incorrect approval amount")
    for a in endpoints:
        if a.key_env:
            require(os.getenv(a.key_env, "").strip(), f"missing {a.key_env}")


def post(spec, path, body):
    url = urlsplit(spec.endpoint)
    cls = HTTPSConnection if url.scheme == "https" else HTTPConnection
    client = cls(url.hostname, url.port, timeout=30)
    headers = {"Content-Type": "application/json"}
    if spec.provider == "anthropic":
        headers.update({"x-api-key": os.environ[spec.key_env], "anthropic-version": "2023-06-01"})
    elif spec.key_env:
        headers["Authorization"] = "Bearer " + os.environ[spec.key_env]
    try:
        client.request("POST", url.path + path, body, headers)
        response = client.getresponse()
        if response.status != 200:
            raise Failed(f"http_{response.status}")
        return json.loads(response.read(2_000_000))
    finally:
        client.close()


def cost(a, i, o):
    return (i * amount(a.input_per_million) + o * amount(a.output_per_million)) / 1_000_000


class Ledger:
    def __init__(self, plan, path, *, paid=False, approved=None, local=False):
        check_approval(plan, paid, approved, local)
        self.plan = plan
        self.journal = Journal(path)
        self.spend = Decimal(0)
        self.calls = 0
        self.events = []
        self.stopped = None
        self.models = {}
        self.phase = "setup"

    def dispatch(self, a, role, path, payload):
        body = json.dumps(payload, allow_nan=False).encode()
        output = 0 if role == "embedding" else a.max_tokens
        reserve = cost(a, INPUT_LIMIT, output)
        if (
            self.stopped
            or a != getattr(self.plan, role)
            or len(body) > INPUT_LIMIT - 512
            or self.calls >= self.plan.max_calls
            or self.spend + reserve > amount(self.plan.max_usd)
        ):
            self.stopped = self.stopped or "dispatch_blocked"
            raise Failed(self.stopped)
        self.calls += 1
        ref = {"call": self.calls, "phase": self.phase, "role": role, "model": a.model}
        self.journal.write("reserved", **ref, reserved_usd=float(reserve))
        start = perf_counter()
        self.stopped = "unresolved_dispatch"
        try:
            data = post(a, path, body)
            usage = data["usage"]
            anthropic = a.provider == "anthropic"
            i = usage["input_tokens" if anthropic else "prompt_tokens"]
            o = (
                0
                if role == "embedding"
                else usage["output_tokens" if anthropic else "completion_tokens"]
            )
            model = data["model"]
            require(
                type(i) is int
                and 0 < i <= INPUT_LIMIT
                and type(o) is int
                and 0 <= o <= output
                and not usage.get("cache_creation_input_tokens")
                and not usage.get("cache_read_input_tokens")
                and data.get("service_tier") in (None, "default", "standard")
                and usage.get("service_tier") in (None, "standard"),
                "unexpected usage",
            )
            require(
                isinstance(model, str)
                and model
                and (
                    model == a.model
                    or model.startswith(a.model + "-")
                    or model == a.model + ":latest"
                )
                and model == self.models.setdefault(role, model),
                "model drift",
            )
            charge = cost(a, i, o)
            self.spend += charge
            event = {
                **ref,
                "returned_model": model,
                "input_tokens": i,
                "output_tokens": o,
                "estimated_usd": float(charge),
                "latency_ms": (perf_counter() - start) * 1000,
            }
            self.events.append(event)
            self.journal.write("usage", **event)
            self.stopped = None
            return data, Usage(i, o, float(charge))
        except Exception as error:  # noqa: BLE001 - never copy transport exception bodies
            reason = str(error) if isinstance(error, Failed) else "unknown_usage_or_transport_error"
            self.journal.write("stopped", **ref, reason=reason)
            raise Failed(reason) from None

    def totals(self):
        return {
            "api_requests": self.calls,
            "known_estimated_usd": float(self.spend),
            "estimated_usd": None if self.stopped == "unresolved_dispatch" else float(self.spend),
            "returned_models": self.models,
            "billed_usd": None,
            "stop_reason": self.stopped,
        }


def request(ledger, a, role, text, system=None):
    is_embedding = role == "embedding"
    anthropic = a.provider == "anthropic"
    payload = {"model": a.model}
    if is_embedding:
        endpoint = "/embeddings"
        payload["input"] = text
    else:
        messages = [{"role": "user", "content": text}]
        payload["messages"] = messages
        if anthropic:
            endpoint = "/messages"
            payload.update(system=system, max_tokens=a.max_tokens, service_tier="standard_only")
            if a.model == "claude-opus-5-5":
                payload.update(
                    thinking={"type": "adaptive", "display": "summarized"},
                    output_config={"effort": "low"},
                )
        else:
            endpoint = "/chat/completions"
            messages.insert(0, {"role": "system", "content": system})
            payload[a.token_field] = a.max_tokens
    data, usage = ledger.dispatch(a, role, endpoint, payload)
    try:
        if is_embedding:
            (item,) = data["data"]
            values = item["embedding"]
            require(
                type(values) is list
                and values
                and any(values)
                and all(type(x) in (int, float) and math.isfinite(x) for x in values),
                "invalid embedding",
            )
            return values, usage, None
        if anthropic:
            require(data["stop_reason"] == "end_turn", "truncated")
            (answer,) = [b["text"] for b in data["content"] if b["type"] == "text"]
            summary = provider_summary(data)
        else:
            (choice,) = data["choices"]
            require(choice["finish_reason"] == "stop", "truncated")
            answer = choice["message"]["content"]
            summary = {"status": "not_returned", "summaries": []}
        action = json.loads(answer)
        require(type(action) is dict, "expected one JSON action")
        return action, usage, summary
    except (ValueError, TypeError, KeyError, OverflowError):
        ledger.stopped = "invalid_response"
        raise Failed(ledger.stopped) from None


class Chat:
    remote = True

    def __init__(self, ledger):
        self.ledger = ledger
        self.spec = ledger.plan.llm
        self.name = self.spec.provider

    def complete(self, prompt):
        text = json.dumps({"request": prompt.request, "observations": prompt.history})
        action, usage, summary = request(self.ledger, self.spec, "llm", text, prompt.instructions)
        self.ledger.events[-1]["provider_summary"] = summary
        return Reply(action, usage)


class Builder:
    def __init__(self, ledger):
        self.ledger = ledger
        self.spec = ledger.plan.builder
        self.name = self.spec.provider

    def propose(self, evidence, journal, usage):
        usage.update(
            model=self.spec.model,
            calls=1,
            input_tokens=None,
            output_tokens=None,
            estimated_usd=None,
        )
        action, counts, summary = request(
            self.ledger, self.spec, "builder", json.dumps(evidence, sort_keys=True), SYSTEM
        )
        usage.update(
            input_tokens=counts.input_tokens,
            output_tokens=counts.output_tokens,
            estimated_usd=counts.cost_usd,
            provider_summary=summary,
        )
        journal.write("response", usage=usage)
        return action
