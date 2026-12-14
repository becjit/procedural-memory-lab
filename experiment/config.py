"""Strict, data-only experiment configuration. Never take credentials from YAML."""

import math
import re
from dataclasses import asdict, dataclass, fields
from decimal import Decimal
from pathlib import Path
from urllib.parse import urlsplit

import yaml

from learning.source import require

ROLES = {
    "embedding": {"mock", "huggingface", "sentence_transformers", "openai"},
    "llm": {"mock", "anthropic", "openai"},
    "builder": {"mock", "registered", "anthropic", "openai"},
}
HOSTS = {"anthropic": "https://api.anthropic.com/v1", "openai": "https://api.openai.com/v1"}


class Strict(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        result = super().construct_mapping(node, deep)
        require(len(result) == len(node.value), "duplicate YAML field")
        return result


def amount(value):
    require(
        type(value) in (float, int) and math.isfinite(value) and 0 <= value <= 100000,
        "invalid monetary amount",
    )
    return Decimal(str(value))


@dataclass(frozen=True)
class Adapter:
    provider: str
    model: str = ""
    revision: str = ""
    device: str = "cpu"
    pooling: str = "mean"
    prefix: str = ""
    base_url: str = ""
    max_tokens: int = 1024
    token_field: str = "max_completion_tokens"
    input_per_million: float = 0
    output_per_million: float = 0

    @property
    def endpoint(self):
        return self.base_url or HOSTS.get(self.provider, "")

    @property
    def local(self):
        return urlsplit(self.endpoint).hostname in ("127.0.0.1", "localhost", "::1")

    @property
    def key_env(self):
        if self.local:
            return None
        if self.provider == "anthropic":
            return "ANTHROPIC_API_KEY"
        return "OPENAI_API_KEY" if self.endpoint == HOSTS["openai"] else "COMPAT_API_KEY"


def adapter(role, data):
    require(isinstance(data, dict) and data.get("provider") in ROLES[role], "invalid provider")
    provider = data["provider"]
    allowed = {"provider"}
    if provider in ("huggingface", "sentence_transformers"):
        allowed.update(("model", "revision", "device", "prefix"))
        if provider == "huggingface":
            allowed.add("pooling")
    if provider in HOSTS:
        allowed.update(("model", "input_per_million"))
        if role != "embedding":
            allowed.update(("max_tokens", "output_per_million"))
            if provider == "openai":
                allowed.add("token_field")
        if provider == "openai":
            allowed.add("base_url")
    require(set(data) <= allowed, "unknown or incompatible adapter setting")
    a = Adapter(**data)
    if provider in ("mock", "registered"):
        return a
    require(
        isinstance(a.model, str)
        and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_./:-]{0,149}", a.model)
        and ".." not in a.model,
        "invalid model name",
    )
    if provider not in HOSTS:
        require(
            re.fullmatch("[a-f0-9]{40}", a.revision)
            and a.device in ("cpu", "mps", "cuda")
            and a.pooling in ("cls", "last", "mean")
            and isinstance(a.prefix, str),
            "invalid embedding settings",
        )
        return a
    url = urlsplit(a.endpoint)
    require(
        url.hostname
        and not url.username
        and not url.password
        and not url.query
        and not url.fragment
        and re.fullmatch(r"https?://[a-zA-Z0-9.:\[\]-]+(?:/[a-zA-Z0-9_.-]+)*", a.endpoint)
        and (url.scheme == "https" or a.local),
        "use HTTPS or a loopback server",
    )
    require(
        type(a.max_tokens) is int
        and 1 <= a.max_tokens <= 8192
        and a.token_field in ("max_tokens", "max_completion_tokens"),
        "invalid token settings",
    )
    prices = [amount(a.input_per_million)]
    if role != "embedding":
        prices.append(amount(a.output_per_million))
    require(
        all(v == 0 for v in prices) if a.local else all(v > 0 for v in prices),
        "set positive hosted rates or zero loopback rates",
    )
    return a


@dataclass(frozen=True)
class Plan:
    embedding: Adapter
    llm: Adapter
    builder: Adapter
    max_usd: float = 0
    max_calls: int = 1000
    limit: int = 100
    usd_per_hour: float = 0

    def public(self):
        return asdict(self)

    def network(self):
        return [a for a in (self.embedding, self.llm, self.builder) if a.provider in HOSTS]


def load_plan(path: Path):
    data = yaml.load(path.read_text(), Loader=Strict)
    require(
        isinstance(data, dict)
        and set(data) <= {f.name for f in fields(Plan)}
        and set(ROLES) <= set(data),
        "invalid experiment fields",
    )
    for role in ROLES:
        data[role] = adapter(role, data[role])
    plan = Plan(**data)
    amount(plan.usd_per_hour)
    budget = amount(plan.max_usd)
    require(
        type(plan.limit) is int
        and 1 <= plan.limit <= 100
        and type(plan.max_calls) is int
        and 1 <= plan.max_calls <= 10000,
        "invalid limits",
    )
    require(
        not any(not a.local for a in plan.network()) or budget > 0,
        "hosted inference requires max_usd",
    )
    return plan
