"""Opt-in extension to V3, after an abstention. No changes to the pinned router."""

import json
import re
import subprocess
import sys
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns

from m2.embedding import MIN_SIMILARITY, CPUEncoder, Index
from m2.retail import POLICY, REGISTRY, STATES, TOOL, Denied, extract
from m2.router import Router, timed
from pilot.retail import RetailSession, intent

from .builder import ID

WORKER = Path(__file__).with_name("worker.py")


def interpret(source, **bindings):
    payload = json.dumps(dict(source=source, **bindings)).encode()
    if len(payload) > 4096:
        raise Denied("oversized_input")
    try:
        result = subprocess.run(
            [sys.executable, "-I", "-S", "-B", str(WORKER.resolve())],
            input=payload,
            env={},
            cwd="/",
            capture_output=True,
            check=True,
            timeout=2,
        )
        return json.loads(result.stdout)
    except (OSError, ValueError, subprocess.SubprocessError):
        raise Denied("invalid_program_or_worker_failure") from None


class Session(RetailSession):
    def __init__(self, context, orders, artifact=None):
        encoder = CPUEncoder()
        descriptions = {k: p.description for k, p in REGISTRY.items()}
        super().__init__(Router(Index(encoder, descriptions)), context, orders)
        self.artifact = artifact
        if artifact:
            meta, self.code = artifact
            self.index = Index(encoder, {**descriptions, ID: meta["description"]})

    def validate_read(self, request):
        ctx = self.context
        if intent(request.text) != "tracking":
            raise Denied("intent_mismatch")
        if (
            ctx.policy != POLICY
            or self.router.sim.policy != POLICY
            or ctx.authenticated_by not in ("email", "name_zip")
            or ctx.read_allowed is not True
        ):
            raise Denied("access_denied")
        order = self.orders.get(request.args.order_id)
        if not order or order[0] != ctx.user or order[1] not in STATES:
            raise Denied("unavailable_order")

    def route(self, turn, request):
        start = perf_counter_ns()
        prior = super().route(turn, request)
        if (
            not self.artifact
            or prior["execution_attempted"]
            or prior["error_class"] not in ("intent_mismatch", "low_similarity")
        ):
            return prior
        stages = {}
        trace = {
            **prior,
            "stages_ms": stages,
            "base_v3": prior,
            "error_class": None,
            "predicted_procedure_id": None,
            "candidates": {},
            "reads": [],
        }
        try:
            with timed(stages, "retrieve"):
                req = extract(request)
                scores = self.index.search(req.text)
                trace["candidates"] = scores
                if next(iter(scores)) != ID or scores[ID] < MIN_SIMILARITY:
                    raise Denied("no_generated_match")
                trace["predicted_procedure_id"] = ID
            with timed(stages, "validate"):
                self.validate_read(req)
                trace.update(
                    validation_passed=True,
                    procedure_version=self.artifact[0]["version"],
                    code_sha256=sha256(self.code.encode()).hexdigest(),
                )
            with timed(stages, "read"):
                args = asdict(req.args)
                receipt = {"tool": TOOL, "arguments": args}
                trace["reads"].append(receipt)
                obs = self.execute(TOOL, args, request)
                receipt["observation"] = obs
                if (
                    type(obs) is not dict
                    or set(obs) != {"status", "tracking"}
                    or obs["status"] != self.orders[req.args.order_id][1]
                    or type(obs["tracking"]) is not str
                    or not re.fullmatch(r"T-[0-9]{3,12}", obs["tracking"])
                ):
                    raise Denied("missing_or_invalid_tracking")
            with timed(stages, "execute"):
                trace.update(worker_attempted=True)
                value = interpret(self.code, parameters=args, capability=receipt)
                if type(value) is not str or value != obs["tracking"]:
                    raise Denied("invalid_output")
                trace.update(
                    execution_attempted=True,
                    execution_success=True,
                    outcome="executed",
                    result=value,
                )
        except Denied as exc:
            trace["error_class"] = str(exc)
        except Exception:  # noqa: BLE001 - simulator errors are never exposed
            trace["error_class"] = "backend_error"
        trace["route_latency_ms"] = (perf_counter_ns() - start) / 1e6
        return trace
