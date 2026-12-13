"""Optional standalone arm A. No credentials, SDK or sockets on the default path."""

import json
import os
import re
from http.client import HTTPException, HTTPSConnection
from time import perf_counter_ns as clock

from .cache import FAMILY, Prediction, Solver

PROMPT = (
    "Answer only requests for the count of all positive divisors of a single "
    "explicit decimal integer from 1 through 1000000000. Return just the integer "
    "answer. If unsupported, ambiguous or asking anything else, return ABSTAIN."
)


def stub(request: str) -> Prediction:
    return Prediction("skipped_stub")


def source(model: str, *, allow_paid_api: bool = False) -> Solver:
    if not allow_paid_api:
        return stub
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        raise ValueError("paid mode requires ANTHROPIC_API_KEY")

    def solve(request: str) -> Prediction:
        start = clock()
        body = json.dumps(
            {
                "model": model,
                "max_tokens": 256,
                "system": PROMPT,
                "messages": [{"role": "user", "content": request}],
            }
        )
        conn = HTTPSConnection("api.anthropic.com", timeout=60)
        try:
            conn.request(
                "POST",
                "/v1/messages",
                body,
                {
                    "x-api-key": key,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                },
            )
            response = conn.getresponse()
            if response.status != 200:
                raise RuntimeError(f"provider HTTP {response.status}, stopping without retry")
            data = json.loads(response.read())
            answer = "".join(b["text"] for b in data["content"] if b["type"] == "text").strip()
            tokens = {k: data["usage"][k] for k in ("input_tokens", "output_tokens")}
            if any(type(v) is not int or v < 0 for v in tokens.values()):
                raise ValueError
        except (OSError, HTTPException, KeyError, ValueError, TypeError, AttributeError):
            raise RuntimeError(
                "provider request or response failed, stopping without retry"
            ) from None
        finally:
            conn.close()
        stages = {"model": clock() - start}
        if data.get("stop_reason") == "end_turn":
            if answer == "ABSTAIN":
                return Prediction("abstain", tokens=tokens, stages_ns=stages)
            if re.fullmatch(r"[0-9]{1,10}", answer):
                return Prediction("answered", int(answer), FAMILY, tokens=tokens, stages_ns=stages)
        return Prediction("invalid_response", tokens=tokens, stages_ns=stages)

    return solve
