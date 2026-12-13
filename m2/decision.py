"""Optional TypeSafe Choice adapter. Offline runs never import the SDK."""

import math
import os
from dataclasses import dataclass
from typing import Protocol

from .retail import REGISTRY

MODEL = "jev-1.14.0"
SDK = "0.7.6"
MIN_CONFIDENCE = 0.70
HTTP_TIMEOUT = 10.0


@dataclass(frozen=True)
class Decision:
    choice: str
    confidence: float
    probabilities: dict[str, float]
    input_tokens: int | None = None
    output_tokens: int | None = None


class DecisionProvider(Protocol):
    def decide(self, text: str, candidates: tuple[str, ...]) -> Decision: ...


def checked(decision: Decision, candidates: tuple[str, ...]) -> Decision:
    options = {*candidates, "none"}
    probabilities = decision.probabilities
    if decision.choice not in options or set(probabilities) != options:
        raise ValueError("invalid decision labels")
    for value in [decision.confidence, *probabilities.values()]:
        if type(value) not in (float, int) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("invalid decision score")
    if not math.isclose(sum(probabilities.values()), 1, abs_tol=0.001):
        raise ValueError("invalid distribution")
    for count in (decision.input_tokens, decision.output_tokens):
        if count is not None and (type(count) is not int or count < 0):
            raise ValueError("invalid token count")
    return decision


class MockDecision:
    """Deterministic wiring check. No measured model decision."""

    def decide(self, text: str, candidates: tuple[str, ...]) -> Decision:
        return Decision(
            candidates[0], 1.0, {k: float(k == candidates[0]) for k in (*candidates, "none")}
        )


class Jev:
    def __init__(self, *, allow_paid: bool = False, budget: int = 0):
        if not allow_paid or type(budget) is not int or budget < 1:
            raise PermissionError("live Jev disabled")
        self.remaining = budget
        self.calls = 0

    def decide(self, text: str, candidates: tuple[str, ...]) -> Decision:
        if self.remaining <= 0 or not os.getenv("TYPESAFE_API_KEY", "").strip():
            raise PermissionError("live Jev unavailable")
        if os.getenv("TYPESAFE_BASE_URL") or os.getenv("TYPESAFE_LOG_LEVEL"):
            raise PermissionError("unexpected SDK overrides")
        import typesafe_sdk as sdk

        criteria = {key: REGISTRY[key].description + " (read only)" for key in candidates}
        criteria["none"] = "Ambiguous, unsupported, negated, or requests a change"
        question = sdk.Choice(
            instructions="Select the single requested read-only check, or none.", criteria=criteria
        )
        with sdk.TypeSafeClient(
            model=MODEL, timeout=HTTP_TIMEOUT, retry=sdk.RetryPolicy(max_retries=0)
        ) as client:
            self.remaining -= 1
            self.calls += 1
            response = client.system_one(state=text, questions={"route": question})
            if response.model != MODEL:
                raise ValueError("unexpected Jev version")
            answer = response.choices["route"]
            return checked(
                Decision(
                    answer.choice,
                    answer.confidence,
                    dict(answer.probabilities),
                    response.usage.input_tokens,
                    response.usage.output_tokens,
                ),
                candidates,
            )
