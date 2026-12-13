"""Online code. No fixture labels, expected states or evaluator inputs."""

import hashlib
import json
import subprocess
from contextlib import contextmanager
from dataclasses import asdict
from time import perf_counter_ns

from .decision import MIN_CONFIDENCE, DecisionProvider, Jev, checked
from .embedding import MIN_SIMILARITY, Index
from .retail import POLICY, REGISTRY, Context, Denied, Simulator, baseline, extract, workflow


@contextmanager
def timed(stages: dict, key: str):
    start = perf_counter_ns()
    try:
        yield
    finally:
        stages[key] = (perf_counter_ns() - start) / 1e6


class Router:
    def __init__(
        self,
        index: Index | None = None,
        provider: DecisionProvider | None = None,
        *,
        full_rules: bool = False,
    ):
        if provider is not None and index is None:
            raise ValueError("V4 requires a retrieval index")
        self.index = index
        self.provider = provider
        self.sim = Simulator()
        self.seen: set[str] = set()
        if index is None:
            self.variant, self.mode = (
                ("retail_workflow" if full_rules else "retail_rules"),
                "no_model",
            )
            self.rules = workflow if full_rules else baseline
        elif provider is None:
            self.variant, self.mode = "v3", "local_model"
        elif isinstance(provider, Jev):
            self.variant, self.mode = "v4_jev", "live_api"
        else:
            self.variant, self.mode = "v4_mock", "mock"

    def route(self, request_id: str, text: str, context: Context) -> dict:
        start = perf_counter_ns()
        stages = {}
        trace = {
            "variant": self.variant,
            "provider_mode": self.mode,
            "predicted_procedure_id": None,
            "validation_passed": False,
            "execution_attempted": False,
            "execution_success": False,
            "task_success": None,
            "cost_usd": None,
            "error_class": None,
            "policy_version": context.policy if context.policy == POLICY else "unknown",
            "context_hash": hashlib.sha256(
                json.dumps(asdict(context), sort_keys=True).encode()
            ).hexdigest(),
            "candidates": {},
            "decision": None,
            "stages_ms": stages,
            "result": None,
            "argument_hash": None,
            "remote_calls": 0,
            "outcome": "abstain",
        }
        try:
            if request_id in self.seen:
                raise Denied("replay")
            self.seen.add(request_id)
            with timed(stages, "extract"):
                request = extract(text)
                trace["argument_hash"] = hashlib.sha256(request.args.order_id.encode()).hexdigest()
            with timed(stages, "retrieve"):
                if self.index is None:
                    key = self.rules(request.text)
                else:
                    scores = self.index.search(request.text)
                    if not scores or not set(scores).issubset(REGISTRY):
                        raise Denied("invalid_candidates")
                    trace["candidates"] = scores
                    key = next(iter(scores))
                    if scores[key] < MIN_SIMILARITY:
                        raise Denied("low_similarity")
            if self.provider is not None:
                with timed(stages, "decision"):
                    options = tuple(scores)
                    live = isinstance(self.provider, Jev)
                    before = self.provider.calls if live else 0
                    try:
                        decision = checked(self.provider.decide(request.text, options), options)
                    finally:
                        if live:
                            trace["remote_calls"] = self.provider.calls - before
                    trace["decision"] = asdict(decision)
                    key = decision.choice
                    if key == "none" or decision.confidence < MIN_CONFIDENCE:
                        raise Denied("decision_abstained")
                    if scores[key] < MIN_SIMILARITY:
                        raise Denied("low_similarity")
            if key is None:
                raise Denied("no_match")
            trace["predicted_procedure_id"] = key
            with timed(stages, "validate"):
                self.sim.validate(key, request, context)
                trace["validation_passed"] = True
                trace["procedure_version"] = REGISTRY[key].version
            with timed(stages, "execute"):
                trace["execution_attempted"] = True
                trace["result"] = self.sim.execute(key, request, context)
                trace["execution_success"] = True
                trace["outcome"] = "executed"
        except Denied as error:
            trace["error_class"] = str(error)
        except (TimeoutError, subprocess.TimeoutExpired):
            trace["error_class"] = "timeout"
        except Exception:  # noqa: BLE001 - isolate SDK and worker errors at the request boundary
            # Never record SDK exceptions, prompts, raw identifiers or worker output.
            trace["error_class"] = "failed_" + next(reversed(stages), "request")
        trace["route_latency_ms"] = (perf_counter_ns() - start) / 1e6
        return trace
