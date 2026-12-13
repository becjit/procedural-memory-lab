"""No domain or provider imports. Evaluators own all hidden labels."""

import hashlib
import json
from dataclasses import dataclass
from typing import Protocol


def digest(data: object) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class Task:
    id: str
    turns: tuple[str, ...]


@dataclass(frozen=True)
class Prompt:
    instructions: str
    request: str
    # Only visible tool observations for this request, never evaluation data.
    history: tuple[dict, ...] = ()


@dataclass(frozen=True)
class Usage:
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None
    cache_read_tokens: int | None = None
    cache_write_tokens: int | None = None


@dataclass(frozen=True)
class Reply:
    action: dict
    usage: Usage = Usage()


class Model(Protocol):
    name: str
    remote: bool

    def complete(self, prompt: Prompt) -> Reply: ...


class Environment(Protocol):
    instructions: str

    def fingerprint(self) -> str: ...
    def route(self, turn: int, request: str) -> dict: ...
    def execute(self, name: str, arguments: dict, request: str) -> dict: ...
    def accept(self, answer: object, history: tuple[dict, ...]) -> bool: ...


class Benchmark(Protocol):
    name: str

    def load(self) -> list[Task]: ...
    def reset(self, task: Task, mode: str) -> Environment: ...
    def evaluate(self, task: Task, environment: Environment, turns: list[dict]) -> dict: ...


class Metrics(Protocol):
    def __call__(self, results: list[dict]) -> dict: ...
