"""One conservative authorization pool. All monetary arithmetic uses integer micro-USD."""

import json
import os
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from pilot.providers import Failed, Settings

IDS = ("11", "25")
MODES = ("llm_only", "v3_fallback")
SETTINGS = Settings("claude-opus-5-5", max_tokens=1024, timeout_seconds=30, retries=0, max_steps=2)
PRICE_SOURCE = "https://platform.claude.com/docs/en/about-claude/pricing"
INPUT_RATE, OUTPUT_RATE = 4, 20  # USD / million tokens = micro-USD per token
CAP = 5_000_000
INPUT_LIMIT = 4096
PAYLOAD_LIMIT = 2048
MESSAGE_RESERVE = INPUT_LIMIT * INPUT_RATE + SETTINGS.max_tokens * OUTPUT_RATE
CALLS_PER_ARM = 4
CALLS_PER_TASK = 8
TASK_INPUT = 32768
TASK_OUTPUT = 8192


def plan() -> dict:
    worst = len(IDS) * CALLS_PER_TASK * MESSAGE_RESERVE
    if worst > CAP or CAP > 5_000_000:
        raise Failed("plan_over_budget")
    return {
        "task_ids": IDS,
        "modes": MODES,
        "settings": asdict(SETTINGS),
        "service_tier": "standard_only",
        "effort": "low",
        "jev_enabled": False,
        "max_calls_per_task_mode": CALLS_PER_ARM,
        "max_calls_per_task": CALLS_PER_TASK,
        "max_input_tokens_per_task": TASK_INPUT,
        "max_output_tokens_per_task": TASK_OUTPUT,
        "max_input_tokens_per_call": INPUT_LIMIT,
        "max_payload_bytes": PAYLOAD_LIMIT,
        "max_input_count_estimate": INPUT_LIMIT // 2,
        "max_messages": len(IDS) * CALLS_PER_TASK,
        "max_count_checks": len(IDS) * CALLS_PER_TASK,
        "cap_usd": CAP / 1e6,
        "maximum_reserved_usd": worst / 1e6,
        "price_usd_per_million": {"input": INPUT_RATE, "output": OUTPUT_RATE},
        "price_source": PRICE_SOURCE,
        "price_checked": "2026-12-13",
    }


class Journal:
    """Append before dispatch. A crash leaves an auditable, non-resumable run."""

    def __init__(self, path: Path):
        self.path = path / "events.jsonl"
        self.path.touch(mode=0o600, exist_ok=False)

    def write(self, event: str, **fields):
        line = json.dumps(
            {"utc": datetime.now(UTC).isoformat(), "event": event, **fields}, allow_nan=False
        )
        with self.path.open("a") as stream:
            stream.write(line + "\n")
            stream.flush()
            os.fsync(stream.fileno())


@dataclass
class Limits:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0


class Budget:
    def __init__(self, journal: Journal):
        self.journal = journal
        self.tasks = {task: Limits() for task in IDS}
        self.arms = {(task, mode): 0 for task in IDS for mode in MODES}
        self.reserved = 0
        self.estimated = 0
        self.pending = False
        self.stopped = False

    def reserve(self, task: str, mode: str, turn: int, payload_bytes: int) -> dict:
        if self.stopped or self.pending or (task, mode) not in self.arms:
            raise Failed("closed_budget")
        limit = self.tasks[task]
        if not 0 < payload_bytes <= PAYLOAD_LIMIT:
            raise Failed("payload_too_large")
        if self.arms[task, mode] >= CALLS_PER_ARM or limit.calls >= CALLS_PER_TASK:
            raise Failed("task_call_limit")
        if (
            limit.input_tokens + INPUT_LIMIT > TASK_INPUT
            or limit.output_tokens + SETTINGS.max_tokens > TASK_OUTPUT
        ):
            raise Failed("task_token_limit")
        if self.reserved + MESSAGE_RESERVE > min(CAP, 5_000_000):
            raise Failed("dollar_limit")
        self.pending = True
        limit.calls += 1
        limit.input_tokens += INPUT_LIMIT
        limit.output_tokens += SETTINGS.max_tokens
        self.arms[task, mode] += 1
        self.reserved += MESSAGE_RESERVE
        ref = {"task_id": task, "mode": mode, "turn": turn, "call": self.arms[task, mode]}
        self.journal.write(
            "reserved",
            **ref,
            payload_bytes=payload_bytes,
            task_reserved=asdict(limit),
            total_reserved_microusd=self.reserved,
        )
        return ref

    def settle(self, ref: dict, cost: int | None, **details):
        if not self.pending or self.stopped:
            raise Failed("closed_budget")
        if cost is not None:
            if not 0 <= cost <= MESSAGE_RESERVE:
                raise Failed("excess_charge")
            self.estimated += cost
        self.journal.write("completed", **ref, estimated_microusd=cost, **details)
        self.pending = False
