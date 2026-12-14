"""Single-capability experiment. No benchmark answers or learner in the request path."""

import re
from dataclasses import asdict
from time import perf_counter_ns

from learning.builder import ID
from learning.runtime import interpret
from m2.retail import POLICY, STATES, TOOL, Denied, extract
from m2.router import Router, timed
from pilot.retail import RetailSession, intent

from .retrieval import classify, guard, require_reference


def mock_answer(prompt):
    """Simple tool-using mock. No simulation of live Opus quality or delay."""
    if prompt.history:
        return {"answer": prompt.history[-1]["observation"].get("tracking") or "abstain"}
    try:
        req, text = guard(prompt.request)
        require_reference(text)
    except Denied:
        return {"answer": "abstain"}
    if "tracking" not in req.text.split():
        return {"answer": "abstain"}
    return {"tool": TOOL, "arguments": asdict(req.args)}


class TrackingSession(RetailSession):
    def __init__(self, context, orders, strategy, artifact, search=None, thresholds=None):
        super().__init__(Router(), context, orders)
        self.strategy = strategy
        self.meta, self.code = artifact
        self.search = search
        self.thresholds = thresholds
        self.reads = []

    def authorize(self, name, args, text):
        # Deliberately independent of wording, class scores and evaluator labels.
        req = extract(text)
        if (
            name != TOOL
            or args != asdict(req.args)
            or self.meta["allowed_tools"] != [TOOL]
            or self.meta["permissions"] != ["own_order:read"]
        ):
            raise Denied("tool_or_argument_mismatch")
        c = self.context
        if (
            c.policy != POLICY
            or self.router.sim.policy != POLICY
            or self.meta["policy_version"] != POLICY
            or c.authenticated_by not in {"email", "name_zip"}
            or c.read_allowed is not True
        ):
            raise Denied("access_denied")
        record = self.orders.get(req.args.order_id)
        if not record or record[0] != c.user or record[1] not in STATES:
            raise Denied("unavailable_order")
        return record

    def execute(self, name, arguments, request):
        try:
            _, text = guard(request)
            require_reference(text)
            _, status, tracking = self.authorize(name, arguments, request)
        except Denied:
            return {"denied": True}
        self.reads.append({"tool": name, "arguments": arguments})
        if type(tracking) is not str or not re.fullmatch(
            self.meta["result_schema"]["pattern"], tracking
        ):
            return {"denied": True}
        return {"status": status, "tracking": tracking}

    def route(self, turn, request):
        start = perf_counter_ns()
        stages = {}
        route = {
            "strategy": self.strategy,
            "stages_ms": stages,
            "validation_passed": False,
            "execution_attempted": False,
            "execution_success": False,
            "outcome": "abstain",
            "error_class": None,
            "result": None,
        }
        try:
            with timed(stages, "extract"):
                req, text = guard(request)
            with timed(stages, "applicability"):
                if self.strategy == "semantic":
                    scores = self.search.score(text)
                    route.update(scores)
                    reason = classify(scores, self.thresholds)
                    if reason:
                        raise Denied(reason)
                elif self.strategy == "rules":
                    if not {"tracking", "tracker", "track"}.intersection(text.split()):
                        raise Denied("no_keyword")
                elif self.strategy == "legacy":
                    if intent(req.text) != "tracking":
                        raise Denied("legacy_intent_mismatch")
                else:
                    raise ValueError("unknown strategy")
                require_reference(text)
            with timed(stages, "authorize"):
                args = asdict(req.args)
                self.authorize(TOOL, args, request)
                route.update(
                    validation_passed=True, procedure=ID if self.strategy == "semantic" else None
                )
            with timed(stages, "execute"):
                route["execution_attempted"] = True
                obs = self.execute(TOOL, args, request)
                if "tracking" not in obs:
                    raise Denied("invalid_or_missing_tracking")
                receipt = {"tool": TOOL, "arguments": args, "observation": obs}
                route["receipt"] = receipt
                # A conventional workflow directly accesses the same validated tool.
                value = (
                    interpret(self.code, parameters=args, capability=receipt)
                    if self.strategy == "semantic"
                    else obs["tracking"]
                )
                if value != obs["tracking"]:
                    raise Denied("output_mismatch")
                route.update(execution_success=True, outcome="executed", result=value)
        except Denied as err:
            route["error_class"] = str(err)
        route["route_latency_ms"] = (perf_counter_ns() - start) / 1e6
        return route
