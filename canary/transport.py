"""Opus canary only. No retries, external tools, provider-side caching or redirects."""

import json
import os
import re
from http.client import HTTPSConnection
from pathlib import Path
from time import perf_counter_ns

from pilot.contracts import Prompt, Reply, Usage
from pilot.providers import Failed
from pilot.retail import mock_reply

from .guard import INPUT_LIMIT, INPUT_RATE, OUTPUT_RATE, SETTINGS, Budget


def credential(root: Path) -> str | None:
    """Read one literal variable without sourcing a script or populating os.environ."""
    key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    path = root / ".env"
    if not key and path.is_file() and not path.is_symlink():
        found = []
        for line in path.read_text().splitlines():
            match = re.fullmatch(
                r"""\s*(?:export\s+)?ANTHROPIC_API_KEY\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s#]*))\s*(?:#.*)?""",
                line,
            )
            if match:
                found.append(next(s for s in match.groups() if s is not None))
        if len(found) == 1:
            key = found[0]
    return key if re.fullmatch(r"sk-ant-[a-zA-Z0-9_-]{16,}", key) else None


def post(key: str, endpoint: str, payload: bytes) -> dict:
    client = HTTPSConnection("api.anthropic.com", timeout=SETTINGS.timeout_seconds)
    try:
        client.request(
            "POST",
            endpoint,
            payload,
            headers={
                "x-api-key": key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
        )
        response = client.getresponse()
        if response.status != 200:
            raise Failed(f"http_{response.status}")
        data = json.loads(response.read(1_000_000))
        if type(data) is not dict:
            raise Failed("invalid_response")
        return data
    finally:
        client.close()


def parse(data: dict) -> tuple[Reply, int]:
    if data.get("model") != SETTINGS.model:
        raise Failed("unexpected_model")
    usage = data.get("usage")
    if type(usage) is not dict:
        raise Failed("missing_usage")
    i, o = usage.get("input_tokens"), usage.get("output_tokens")
    if (
        type(i) is not int
        or type(o) is not int
        or not 0 < i <= INPUT_LIMIT
        or not 0 <= o <= SETTINGS.max_tokens
        or usage.get("cache_creation_input_tokens", 0)
        or usage.get("cache_read_input_tokens", 0)
        or usage.get("service_tier", "standard") != "standard"
    ):
        raise Failed("unexpected_usage")
    cost = i * INPUT_RATE + o * OUTPUT_RATE
    action = {}
    # Adaptive thinking can precede text. Never persist thinking or raw output.
    if data.get("stop_reason") == "end_turn":
        try:
            blocks = [b["text"] for b in data["content"] if b["type"] == "text"]
            if len(blocks) == 1:
                action = json.loads(blocks[0])
        except (KeyError, TypeError, ValueError):
            pass
    return Reply(action, Usage(i, o, cost / 1e6, 0, 0)), cost


class Metered:
    def __init__(self, budget: Budget, task: str, mode: str, turn: int, *, key: str | None = None):
        self.budget = budget
        self.task, self.mode, self.turn = task, mode, turn
        self._key = key
        self.remote = key is not None
        self.name = "anthropic" if self.remote else "mock"
        self.sent = 0
        self.count_checks = 0

    def complete(self, prompt: Prompt) -> Reply:
        common = {
            "model": SETTINGS.model,
            "system": prompt.instructions,
            "messages": [
                {
                    "role": "user",
                    "content": json.dumps(
                        {"request": prompt.request, "observations": prompt.history}
                    ),
                }
            ],
        }
        payload = json.dumps(
            {
                **common,
                "max_tokens": SETTINGS.max_tokens,
                "service_tier": "standard_only",
                "output_config": {"effort": "low"},
            }
        ).encode()
        budget = self.budget
        ref = budget.reserve(self.task, self.mode, self.turn, len(payload))
        if self._key is None:
            self.sent += 1
            result = Reply(mock_reply(prompt))
            budget.settle(ref, None, provider="mock")
            return result
        phase = "count_tokens"
        start = perf_counter_ns()
        try:
            self.count_checks += 1
            count = post(self._key, "/v1/messages/count_tokens", json.dumps(common).encode()).get(
                "input_tokens"
            )
            if type(count) is not int or not 0 < count <= INPUT_LIMIT // 2:
                raise Failed("input_count_limit")
            budget.journal.write(
                "dispatch", **ref, count_estimate=count, count_ms=(perf_counter_ns() - start) / 1e6
            )
            phase = "inference"
            self.sent += 1
            start = perf_counter_ns()
            data = post(self._key, "/v1/messages", payload)
            reply, cost = parse(data)
            budget.settle(
                ref,
                cost,
                provider=self.name,
                input_tokens=reply.usage.input_tokens,
                output_tokens=reply.usage.output_tokens,
                inference_ms=(perf_counter_ns() - start) / 1e6,
            )
            return reply
        except Exception as exc:  # noqa: BLE001 - redact provider responses and exceptions
            budget.stopped = True
            error = (
                str(exc)
                if isinstance(exc, Failed)
                else "timeout"
                if isinstance(exc, TimeoutError)
                else "transport_error"
            )
            budget.journal.write("stopped", **ref, phase=phase, error=error)
            raise Failed(error) from None
