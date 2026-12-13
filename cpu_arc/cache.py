"""The only executable procedure and the two frozen cache policies."""

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from time import perf_counter_ns as clock
from types import MappingProxyType

FAMILY = "positive_divisor_count"
MAX_N = 1_000_000_000


def divisor_count(n: int) -> int:
    """Factor by trial division and multiply the exponent choices."""
    if type(n) is not int or not 1 <= n <= MAX_N:
        raise ValueError("expected an integer in 1..1000000000")
    result = 1
    factor = 2
    while factor * factor <= n:
        exponent = 0
        while n % factor == 0:
            n //= factor
            exponent += 1
        result *= exponent + 1
        factor = 3 if factor == 2 else factor + 2
    return result * (2 if n > 1 else 1)


REGISTRY = MappingProxyType({FAMILY: divisor_count})


def normalize(request: str) -> str:
    return " ".join(request.lower().split())


@dataclass
class Prediction:
    status: str
    output: int | None = None
    predicted_family: str | None = None
    arguments: dict[str, int] = field(default_factory=dict)
    rule: str | None = None
    stages_ns: dict[str, int] = field(default_factory=dict)
    tokens: dict[str, int] | None = None


Solver = Callable[[str], Prediction]


def exact_cache(answers: dict[str, int]) -> Solver:
    table = {normalize(q): answer for q, answer in answers.items()}

    def lookup(request: str) -> Prediction:
        start = clock()
        answer = table.get(normalize(request))
        stages = {"router": clock() - start}
        if answer is None:
            return Prediction("exact_miss", stages_ns=stages)
        return Prediction("hit", answer, FAMILY, rule="normalized_exact", stages_ns=stages)

    return lookup


# Match the entire intent. No scanning for a convenient number inside free text.
_NOUN = r"(?:positive )?(?:whole-number )?(?:divisors|factors)"
_NUMBER = r"(?P<n>[0-9]{1,10})"
_RULES = {
    "have": rf"how many {_NOUN} does {_NUMBER} have",
    "of": rf"(?:count|find the number of|what is the number of|number of) (?:the )?{_NOUN} of {_NUMBER}",
    "divide": rf"(?:find )?how many positive integers (?:evenly )?divide {_NUMBER}",
    "possessive": rf"what is {_NUMBER}'s (?:positive )?divisor count",
}
RULES = {name: re.compile(r"(?:please )?" + pattern + r"[?.]?") for name, pattern in _RULES.items()}


def procedure(request: str) -> Prediction:
    start = clock()
    query = normalize(request) if len(request) <= 256 and request.isascii() else ""
    for name, rule in RULES.items():
        match = rule.fullmatch(query)
        if match:
            break
    else:
        return Prediction("no_match", stages_ns={"router": clock() - start})

    routed = clock()
    n = int(match["n"])
    valid = 1 <= n <= MAX_N
    extracted = clock()
    stages = {"router": routed - start, "extraction": extracted - routed}
    if not valid:
        return Prediction("out_of_range", arguments={"n": n}, rule=name, stages_ns=stages)
    execution_start = clock()
    result = REGISTRY[FAMILY](n)
    stages["execution"] = clock() - execution_start
    return Prediction("hit", result, FAMILY, {"n": n}, name, stages)
