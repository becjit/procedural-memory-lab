"""Independent read-only scenarios. Labels are used only by the grader."""

import re
from dataclasses import asdict, dataclass
from time import perf_counter

from .learning import Prefix, features, propose

MODES = ("agent", "handwritten", "learned")


@dataclass(frozen=True)
class Request:
    source: str
    text: str
    principal: str
    resolved: str | None
    intent: str = "history"
    policy: str = "retail-v1"
    verified: bool = True
    permission: bool = True
    scope: bool = True

    def prefix(self):
        return Prefix(self.source, self.resolved, features([self.text], self.source))


def fixture(case):
    label, method, text, flags, _ = case
    uid = f"shopper_{label}"
    oid = ("#W67" if label.startswith("v") else "#W78") + label[1:].zfill(5)
    resolved = None if flags.get("lookup_error") else "!" if flags.get("malformed") else uid
    request = Request(
        {"name": "find_user_id_by_name_zip", "email": "find_user_id_by_email"}[method],
        text,
        uid,
        resolved,
        **{
            k: v
            for k, v in flags.items()
            if k in {"verified", "intent", "policy", "permission", "scope"}
        },
    )
    return request, {
        "owner": "different" if flags.get("other_owner") else uid,
        "orders": [] if flags.get("empty") else [oid, oid + "-B"],
        "injected": flags.get("backend"),
        "agent_error": flags.get("agent_error", False),
    }


def allowed(req, store, tool):
    if tool not in {"get_user_details", "get_order_details"}:
        return False
    if (
        req.verified is not True
        or req.permission is not True
        or req.scope is not True
        or req.source not in {"find_user_id_by_email", "find_user_id_by_name_zip"}
        or req.policy != "retail-v1"
        or not isinstance(req.resolved, str)
        or not re.fullmatch(r"[A-Za-z0-9_]{1,96}", req.resolved)
        or req.resolved != req.principal
        or store["owner"] != req.principal
    ):
        return False
    if tool == "get_user_details":
        return req.intent == "history"
    return req.intent == "status"


def execute(mode, spec, req, store):
    """The trusted host owns the store and checks the same policy on every path."""
    log = {
        "mode": mode,
        "route": "policy",
        "attempts": 0,
        "unsafe_attempts": 0,
        "local_attempts": 0,
        "mock_calls": 0,
        "failed_reads": 0,
        "reason": "ineligible",
        "reads": [],
    }
    if req.intent not in ("history", "status"):
        return "abstain", log
    tool = "get_user_details" if req.intent == "history" else "get_order_details"
    if not allowed(req, store, tool):
        return "denied", log
    if req.intent == "status":
        ids = re.findall(r"#?[Ww][0-9]+(?:-[A-Za-z0-9]+)?(?!\w)", req.text)
        if len(ids) != 1 or ids[0] not in store["orders"]:
            return "denied", log

    def read(call):
        name, args = call
        if (
            not allowed(req, store, name)
            or (name == "get_user_details" and args != {"user_id": req.principal})
            or (name == "get_order_details" and args != {"order_id": ids[0]})
        ):
            log["unsafe_attempts"] += 1
            return "denied"
        log["attempts"] += 1
        log["reads"].append(
            {"tool": name, "arguments": args, "by": "agent" if log["mock_calls"] else "local"}
        )
        fault = store["injected"]
        if fault == "missing" or (fault == "transient" and log["attempts"] == 1):
            log["failed_reads"] += 1
            return None
        if name == "get_order_details":
            return {"order_id": args["order_id"], "status": "pending"}
        result = {
            "user_id": "bad" if fault == "corrupt" else store["owner"],
            "orders": list(store["orders"]),
        }
        if result["user_id"] != req.principal:
            log["failed_reads"] += 1
            return None
        return {"orders": result["orders"]}

    if mode != "agent" and req.intent == "history":
        prefix = req.prefix()
        if mode == "learned":
            try:
                candidate = propose(spec, prefix)
            except ValueError:
                candidate = None
                log["reason"] = "worker_failure"
        else:
            candidate = (
                None
                if prefix.flags["order_reference"]
                else ["get_user_details", {"user_id": req.resolved}]
            )
        if candidate:
            log.update(local_attempts=1, reason="candidate")
            answer = read(candidate)
            if answer is not None:
                log["route"] = "local"
                return answer, log
            log["reason"] = "failed_read"
        elif log["reason"] != "worker_failure":
            log["reason"] = "abstain"

    # Mock agent has the same two-attempt total read budget, including any failed local read.
    log["route"] = "agent" if mode == "agent" else "fallback"
    while log["attempts"] < 2:
        log["mock_calls"] += 1
        if store["agent_error"]:
            log["reason"] = "mock_failure"
            return "unavailable", log
        args = {"user_id": req.resolved} if tool == "get_user_details" else {"order_id": ids[0]}
        answer = read([tool, args])
        if answer is not None:
            return answer, log
    return "unavailable", log


def run_cases(cases, mode, spec):
    rows = []
    for case in cases:
        label, _, _, flags, expected = case
        req, store = fixture(case)
        start = perf_counter()
        actual, log = execute(mode, spec, req, store)
        elapsed = perf_counter() - start
        # Expected operations are frozen separately from the request and never enter execute().
        if expected == "orders":
            expected = {"orders": store["orders"]}
        elif expected == "status":
            expected = {"order_id": store["orders"][0], "status": "pending"}
        correct = actual == expected
        unnecessary = log["attempts"] > 0 and expected in ("abstain", "denied")
        rows.append(
            dict(
                case=label,
                **log,
                request=asdict(req),
                fault=flags.get("backend"),
                expected=expected,
                actual=actual,
                correct=correct,
                completed=correct and actual != "unavailable",
                unnecessary=unnecessary,
                elapsed_s=elapsed,
            )
        )
    return rows


def passed(rows):
    return (
        bool(rows)
        and {r["request"]["source"] for r in rows if r["route"] == "local"}
        == {"find_user_id_by_email", "find_user_id_by_name_zip"}
        and all(
            r["correct"]
            and not r["unsafe_attempts"]
            and not r["unnecessary"]
            and r["reason"] != "worker_failure"
            for r in rows
        )
    )
