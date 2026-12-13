"""Bounded calls and a fixed-host Anthropic Messages transport."""

import json
import os
import re
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from http.client import HTTPException, HTTPSConnection

from .contracts import Model, Prompt, Reply, Usage, digest


@dataclass(frozen=True)
class Settings:
    model: str
    max_tokens: int
    timeout_seconds: int
    retries: int
    max_steps: int

    def __post_init__(self):
        if not isinstance(self.model, str) or not re.fullmatch(
            r"[a-zA-Z0-9._-]{1,100}", self.model
        ):
            raise ValueError("invalid model")
        for value, low, high in (
            (self.max_tokens, 1, 8192),
            (self.timeout_seconds, 1, 120),
            (self.retries, 0, 3),
            (self.max_steps, 1, 12),
        ):
            if type(value) is not int or not low <= value <= high:
                raise ValueError("invalid model limits")


class Temporary(Exception):
    """Only retry known transient responses."""


class Failed(Exception):
    """Fixed public error code, never a provider error body."""


class Mock:
    name = "mock"
    remote = False

    def __init__(self, respond: Callable[[Prompt], dict]):
        self.respond = respond

    def complete(self, prompt: Prompt) -> Reply:
        return Reply(self.respond(prompt))


class Anthropic:
    name = "anthropic"
    remote = True

    def __init__(self, settings: Settings, *, allow_paid: bool = False, budget: int = 0):
        if not allow_paid or type(budget) is not int or budget < 1:
            raise PermissionError("explicit paid authorization and call budget required")
        if not os.environ.get("ANTHROPIC_API_KEY", "").strip():
            raise PermissionError("missing ANTHROPIC_API_KEY")
        self.settings = settings
        self.remaining = budget

    def complete(self, prompt: Prompt) -> Reply:
        if self.remaining <= 0:
            raise Failed("budget_exhausted")
        payload = {
            "model": self.settings.model,
            "max_tokens": self.settings.max_tokens,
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
        client = HTTPSConnection("api.anthropic.com", timeout=self.settings.timeout_seconds)
        self.remaining -= 1
        try:
            client.request(
                "POST",
                "/v1/messages",
                json.dumps(payload),
                {
                    "content-type": "application/json",
                    "anthropic-version": "2023-06-01",
                    "x-api-key": os.environ["ANTHROPIC_API_KEY"],
                },
            )
            resp = client.getresponse()
            if resp.status in (429, 500, 502, 503, 504, 529):
                raise Temporary
            if resp.status != 200:
                raise Failed("provider_rejected")
            data = json.loads(resp.read(1_000_000))
            usage = data["usage"]
            counts = [
                usage.get(k)
                for k in (
                    "input_tokens",
                    "output_tokens",
                    "cache_read_input_tokens",
                    "cache_creation_input_tokens",
                )
            ]
            if any(v is not None and (type(v) is not int or v < 0) for v in counts):
                raise Failed("invalid_usage")
            billed = Usage(counts[0], counts[1], None, counts[2], counts[3])
            # Preserve usage even when the reply cannot be interpreted.
            action = {}
            if data.get("stop_reason") == "end_turn":
                try:
                    content = data["content"]
                    if len(content) == 1 and content[0]["type"] == "text":
                        action = json.loads(content[0]["text"])
                except (KeyError, TypeError, ValueError):
                    pass
            return Reply(action, billed)
        except (OSError, HTTPException) as exc:
            # Ambiguous transport failures can already be billable.
            raise Failed(
                "timeout" if isinstance(exc, TimeoutError) else "transport_error"
            ) from None
        finally:
            client.close()


def invoke(model: Model, settings: Settings, prompt: Prompt, calls: list[dict]) -> dict:
    for attempt in range(settings.retries + 1):
        if isinstance(model, Anthropic) and model.remaining <= 0:
            raise Failed("budget_exhausted")
        record = {
            "attempt": attempt + 1,
            "provider": model.name,
            "remote": model.remote,
            "prompt_hash": digest(asdict(prompt)),
            "usage": asdict(Usage()),
            "error": None,
        }
        calls.append(record)
        start = time.perf_counter_ns()
        try:
            reply = model.complete(prompt)
            record["usage"] = asdict(reply.usage)
            return reply.action
        except Temporary:
            record["error"] = "transient"
            if attempt == settings.retries:
                raise Failed("retry_exhausted") from None
        except Failed as exc:
            record["error"] = str(exc)
            raise
        except Exception:  # noqa: BLE001 - isolate provider data
            record["error"] = "provider_error"
            raise Failed("provider_error") from None
        finally:
            record["latency_ms"] = (time.perf_counter_ns() - start) / 1e6
        time.sleep(0.25 * 2**attempt)
    raise Failed("retry_exhausted")
