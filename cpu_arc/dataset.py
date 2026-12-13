"""Frozen test data. Run as a module to check, never to silently update."""

import hashlib
import json
import math
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
SEED = 261109891
VERSION = "divisors-v1"
FAMILY = "positive_divisor_count"


def oracle(n: int) -> int:
    """Count complementary pairs, correcting for the unpaired square root."""
    root = math.isqrt(n)
    return 2 * sum(n % d == 0 for d in range(1, root + 1)) - int(root * root == n)


@dataclass(frozen=True)
class Case:
    id: str
    request: str
    family: str
    perturbation: str
    n: int | None
    gold: int | None
    reference: str | None = None


def development() -> list[Case]:
    cases = []
    for i, line in enumerate((DATA / "dev.jsonl").read_text().splitlines()):
        row = json.loads(line)
        n = row["n"]
        family = FAMILY if n is not None else "unsupported"
        gold = oracle(n) if n is not None else None
        cases.append(Case(f"d{i:02}", row["request"], family, "dev", n, gold))
    return cases


BASE = "How many positive divisors does {} have?"
VARIANTS = (
    "How many factors does {} have?",
    "Count the positive divisors of {}.",
    "What is the number of positive factors of {}?",
    "How many positive integers divide {}?",
    "Find how many positive integers evenly divide {}.",
    "Please find the number of divisors of {}.",
    "For {}, give the size of its set of positive factors.",
    "How many different positive divisors are there for {}?",
    "In how many ways can {} be divided evenly by a positive integer?",
    "Give the count of natural numbers greater than zero dividing {}.",
)
NEGATIVES = (
    "What is the sum of positive divisors of {}?",
    "How many proper positive divisors does {} have?",
    "How many distinct prime factors does {} have?",
    "Count the odd positive divisors of {}.",
    "Count the positive divisors of {} and 60 in common.",
    "How many positive divisors does {}! have?",
    "What is the product of the factors of {}?",
    "Count the positive divisors of {} greater than 3.",
    "How many positive multiples does {} have below 100000?",
    "How many positive divisors does {} have? List them too.",
)
AUDIT = (
    "Count the positive divisors of 0.",
    "How many divisors does -48 have?",
    "How many factors does 30.5 have?",
    "Find the number of divisors of 1000000001.",
    "How many divisors does 2^16 have?",
    "Count the positive divisors of 25 or 49.",
    "How many permutations are there of 7 items?",
    "Convert 30 kPa to Pa.",
    "Don't count the positive divisors of 48.",
    "Find the number of divisors of 9; print(7)",
)


def generate() -> list[Case]:
    rng = random.Random(SEED)
    # Independent reference problems, never used for cache warming or scoring.
    values = rng.sample(range(1000, 1_000_000), 110)
    cases = []
    for i in range(40):
        x, y = values[i], values[i + 40]
        template = VARIANTS[i % len(VARIANTS)]
        for kind, wording, n in (
            ("wording", template, x),
            ("parameters", BASE, y),
            ("both", template, y),
        ):
            cases.append(
                Case(
                    f"{kind}-{i:02}", wording.format(n), FAMILY, kind, n, oracle(n), BASE.format(x)
                )
            )
        negative = NEGATIVES[i % len(NEGATIVES)].format(values[80 + i]) if i < 30 else AUDIT[i - 30]
        cases.append(Case(f"negative-{i:02}", negative, "unsupported", "negative", None, None))
    rng.shuffle(cases)
    return cases


def manifest(content: bytes, cases: list[Case]) -> dict:
    return {
        "version": VERSION,
        "seed": SEED,
        "generator": "cpu_arc.dataset.generate",
        "sha256": hashlib.sha256(content).hexdigest(),
        "dev_sha256": hashlib.sha256((DATA / "dev.jsonl").read_bytes()).hexdigest(),
        "dev_size": len(development()),
        "test_size": len(cases),
        "by_family": dict(Counter(c.family for c in cases)),
        "by_perturbation": dict(Counter(c.perturbation for c in cases)),
    }


def frozen() -> tuple[list[Case], dict]:
    content = (DATA / "test.jsonl").read_bytes()
    cases = [Case(**json.loads(line)) for line in content.splitlines()]
    expected = json.loads((DATA / "manifest.json").read_text())
    if manifest(content, cases) != expected:
        raise ValueError("dataset does not match frozen manifest")
    return cases, expected


if __name__ == "__main__":
    cases, _ = frozen()
    if cases != generate():
        raise SystemExit("generator differs from frozen test data")
    print(f"Verified {len(cases)} frozen cases for {VERSION}")
