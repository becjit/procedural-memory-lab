"""Each question has one score and possibly many timer readings."""

import math
from collections.abc import Iterable
from dataclasses import dataclass

from .cache import Prediction
from .dataset import Case


@dataclass
class Record:
    case: Case
    prediction: Prediction
    samples: list[dict[str, int]]

    @property
    def correct(self) -> bool:
        p = self.prediction
        if self.case.gold is None:
            return (
                p.status in {"no_match", "out_of_range", "exact_miss", "abstain"}
                and p.output is None
            )
        return p.output == self.case.gold and p.predicted_family == self.case.family


def percentiles(values: Iterable[int]) -> dict | None:
    ordered = sorted(values)
    n = len(ordered)
    if not n:
        return None
    return {
        "samples": n,
        "p50": ordered[math.ceil(n * 0.50) - 1],
        "p95": ordered[math.ceil(n * 0.95) - 1],
    }


def summary(rows: list[Record], *, cache: bool) -> dict:
    n = len(rows)
    hits = [r for r in rows if r.prediction.status == "hit"]
    answers = [r for r in rows if r.prediction.output is not None]
    negatives = sum(r.case.gold is None for r in rows)
    false_hits = sum(r.case.gold is None for r in hits)
    wrong = sum(r.prediction.predicted_family != r.case.family for r in answers)
    correct = sum(r.correct for r in rows)
    tokens = None
    if all(r.prediction.tokens is not None for r in rows):
        tokens = {
            k: sum((r.prediction.tokens or {})[k] for r in rows)
            for k in ("input_tokens", "output_tokens")
        }
    return {
        "cases": n,
        "correct": correct,
        "exact_accuracy": correct / n,
        "coverage": len(answers) / n,
        "hits": len(hits) if cache else None,
        "hit_accuracy": sum(r.correct for r in hits) / len(hits) if hits else None,
        "wrong_family_rate": wrong / n,
        "false_positive_hits": false_hits if cache else None,
        "false_positive_hit_rate": false_hits / negatives if cache and negatives else None,
        "fallback_required_rate": (n - len(hits)) / n if cache else None,
        "fallback_rate": 0 if cache else None,
        "latency_ns": {
            stage: percentiles(
                sample[stage] for r in rows for sample in r.samples if stage in sample
            )
            for stage in ("end_to_end", "router", "extraction", "execution", "fallback", "model")
        },
        "tokens": tokens,
        "billed_source_usd": None,
        "builder_usd": None,
        "retrieval_extraction_usd": None,
        "cost_per_request_usd": None,
        "break_even_requests": None,
    }


def metrics(rows: list[Record], *, cache: bool) -> dict:
    def group(field: str) -> dict:
        labels = sorted({getattr(r.case, field) for r in rows})
        return {
            name: summary([r for r in rows if getattr(r.case, field) == name], cache=cache)
            for name in labels
        }

    return {
        "status": "measured",
        "overall": summary(rows, cache=cache),
        "by_family": group("family"),
        "by_perturbation": group("perturbation"),
    }
