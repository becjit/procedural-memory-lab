"""Read-only simulation of a subset of tau-bench 2.0.0 retail."""

import json
import re
import subprocess
import sys
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType

RELEASE = "989d3285ae669e49503324bdb9981bf14fccedeb"
POLICY = "tau2-retail-v2.0.0@989d328/read-v1"
WORKER = Path(__file__).with_name("worker.py")
WORKER_HASH = "728b6c4e7eac1895723975abcff114ff26916ea38a8f331ef456b404eb17e570"
TIMEOUT = 1.0
ORDER_ID = r"#W[0-9]{7}"
STATES = ("pending", "processed", "delivered", "cancelled")
TOOL = "get_order_details"


@dataclass(frozen=True)
class Procedure:
    id: str
    description: str
    non_goals: tuple[str, ...]
    version: str = "1.0.0"
    policy: str = POLICY

    def metadata(self) -> dict:
        return {
            "id": self.id,
            "version": self.version,
            "description": self.description,
            "non_goals": list(self.non_goals),
            "status": "active",
            "parameters_schema": {
                "type": "object",
                "required": ["order_id"],
                "properties": {"order_id": {"type": "string", "pattern": f"^{ORDER_ID}$"}},
                "additionalProperties": False,
            },
            "preconditions": [
                "verified identity",
                "own order",
                "explicit read scope",
                "unambiguous read intent",
                "current policy and known order state",
            ],
            "policy_version": self.policy,
            "effect": "read",
            "allowed_tools": [TOOL],
            "implementation_ref": f"m2/worker.py@sha256:{WORKER_HASH}#{self.id}",
            "tests_ref": "tests/m2/test_retail.py",
            "provenance": f"handwritten, sierra-research/tau2-bench@{RELEASE}",
        }


REGISTRY = MappingProxyType(
    {
        p.id: p
        for p in (
            Procedure(
                "status", "Check the current order status", ("tracking number", "delivery estimate")
            ),
            Procedure(
                "return_check", "Check the order for return eligibility", ("return", "refund")
            ),
            Procedure(
                "cancel_check", "Check the order for cancellation eligibility", ("cancel", "modify")
            ),
        )
    }
)
# Companion metadata since the supplied procedure schema disallows extra fields.
CONTRACTS = {
    key: {
        "result": {"enum": list(STATES)} if key == "status" else {"type": "boolean"},
        "meaning": "order status" if key == "status" else "status prerequisite only",
        "rollback": "remove ID from active registry and deploy previous pinned release",
    }
    for key in REGISTRY
}


@dataclass(frozen=True)
class Order:
    owner: str
    state: str


ORDERS = MappingProxyType(
    {
        "#W1000001": Order("u1", "pending"),
        "#W1000002": Order("u1", "delivered"),
        "#W1000003": Order("u1", "processed"),
        "#W1000004": Order("u1", "cancelled"),
        "#W2000001": Order("u2", "delivered"),
    }
)


@dataclass(frozen=True)
class Context:
    # Trusted observed session. Authentication itself is outside this slice.
    user: str
    authenticated_by: str
    read_allowed: bool
    policy: str


@dataclass(frozen=True)
class Arguments:
    order_id: str


@dataclass(frozen=True)
class Request:
    text: str
    args: Arguments
    original: str


class Denied(Exception):
    pass


def extract(text: str) -> Request:
    if not isinstance(text, str) or len(text) > 256 or not text.isascii():
        raise Denied("invalid_request")
    normalized = " ".join(text.lower().split()).rstrip("?.")
    matches = re.findall(r"(?<!\w)#w[0-9]{7}\b", normalized)
    if len(matches) != 1:
        raise Denied("ambiguous_or_missing_id")
    return Request(normalized.replace(matches[0], "<id>"), Arguments(matches[0].upper()), text)


# Baseline only recognizes canonical forms. Applicability is a broader independent
# full-utterance allowlist. No substring match can authorize a tool read.
BASELINE = {
    "status": "check order status <id>",
    "return_check": "check return eligibility <id>",
    "cancel_check": "check cancellation eligibility <id>",
}
ORDER = r"(?:(?:my |the )?order )?<id>"
APPLICABLE = {
    "status": rf"(?:where is {ORDER}|(?:track|locate) {ORDER}|(?:show me |what is |check )?(?:the )?(?:order )?(?:status|state|progress|shipping update) (?:of |for |on )?{ORDER}|has {ORDER} (?:arrived|shipped)|is {ORDER} delivered)",
    "return_check": rf"(?:(?:can|may|could) i return {ORDER}|is {ORDER} (?:returnable|eligible for (?:a )?return)|can {ORDER} be returned|(?:can|may) i send {ORDER} back|(?:check )?return eligibility (?:for )?{ORDER}|is a return possible for {ORDER})",
    "cancel_check": rf"(?:(?:can|may|could) i cancel {ORDER}|is {ORDER} (?:cancellable|eligible for cancellation)|can {ORDER} be cancelled|(?:check )?cancellation eligibility (?:for )?{ORDER}|is cancellation possible for {ORDER}|can i call off {ORDER})",
}


def baseline(text: str) -> str | None:
    return next((key for key, form in BASELINE.items() if text == form), None)


def workflow(text: str) -> str | None:
    matches = [
        key for key, pattern in APPLICABLE.items() if re.fullmatch("(?:please )?" + pattern, text)
    ]
    return matches[0] if len(matches) == 1 else None


class Simulator:
    def __init__(self):
        self.policy = POLICY
        self.orders = ORDERS
        self.reads = 0

    def validate(self, key: str, request: Request, context: Context) -> str:
        if (
            key not in REGISTRY
            or REGISTRY[key].policy != self.policy
            or context.policy != self.policy
        ):
            raise Denied("unavailable_procedure_or_policy")
        if (
            context.authenticated_by not in ("email", "name_zip")
            or context.read_allowed is not True
        ):
            raise Denied("access_denied")
        if workflow(request.text) != key:
            raise Denied("intent_mismatch")
        oid = request.args.order_id
        if (
            type(oid) is not str
            or not re.fullmatch(ORDER_ID, oid)
            or extract(request.original) != request
        ):
            raise Denied("bad_argument")
        order = self.orders.get(oid)
        if not order or order.owner != context.user or order.state not in STATES:
            raise Denied("unavailable_order")
        return order.state

    def execute(self, key: str, request: Request, context: Context) -> str | bool:
        # Check the live snapshot again immediately before the only simulated read.
        state = self.validate(key, request, context)
        if sha256(WORKER.read_bytes()).hexdigest() != WORKER_HASH:
            raise Denied("worker_integrity")
        self.reads += 1
        result = subprocess.run(
            [sys.executable, "-I", "-S", "-B", str(WORKER.resolve()), key, state],
            env={},
            cwd="/",
            stdin=subprocess.DEVNULL,
            capture_output=True,
            check=True,
            timeout=TIMEOUT,
        )
        value = json.loads(result.stdout)
        if (key == "status" and value not in STATES) or (
            key != "status" and type(value) is not bool
        ):
            raise Denied("bad_output")
        return value
