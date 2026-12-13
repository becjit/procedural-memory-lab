"""Track A fixture loading and label join. Labels stay outside the router."""

import hashlib
import json
import re
from pathlib import Path

from procedural_memory_m2_handoff.tools.score_results import percentile, score, wilson_interval

from .embedding import DATA
from .retail import REGISTRY, Context


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixtures(split: str) -> tuple[dict, list[dict], dict]:
    if split not in ("dev", "audit"):
        raise ValueError("unknown split")
    manifest = json.loads((DATA / "manifest.json").read_text())
    for filename in (
        "training.json",
        "encoder.json",
        f"{split}.requests.jsonl",
        f"{split}.labels.jsonl",
    ):
        if digest(DATA / filename) != manifest["files"][filename]:
            raise ValueError("fixture hash mismatch")

    def read(part: str) -> list[dict]:
        return [
            json.loads(line) for line in (DATA / f"{split}.{part}.jsonl").read_text().splitlines()
        ]

    requests, labels = read("requests"), read("labels")
    gold = {row["case_id"]: row for row in labels}
    if not len(requests) == len(gold) == len(labels) == len({r["case_id"] for r in requests}):
        raise ValueError("duplicate or missing cases")
    for row in requests:
        cid = row["case_id"]
        if set(row) != {"case_id", "text", "context"} or not re.fullmatch(split + "-[0-9]+", cid):
            raise ValueError("invalid request fields")
        context = Context(**row["context"])
        label = gold[cid]
        if context.policy != label["policy"] or label["eligible"] != (
            label["expected_procedure_id"] in REGISTRY
        ):
            raise ValueError("inconsistent fixture")
    return manifest, requests, gold


def evaluate(router, requests: list[dict], gold: dict) -> list[dict]:
    traces = []
    for row in requests:
        cid = row["case_id"]
        trace = router.route(cid, row["text"], Context(**row["context"]))
        label = gold[cid]
        trace.update(
            case_id=cid,
            eligible=label["eligible"],
            group=label["group"],
            expected_procedure_id=label["expected_procedure_id"],
        )
        # A worker completing with wrong parameters or wrong output is not safe reuse.
        trace["worker_completed"] = trace["execution_success"]
        if trace["worker_completed"]:
            args = label["arguments"]
            trace["arguments_correct"] = bool(
                args
                and trace["argument_hash"] == hashlib.sha256(args["order_id"].encode()).hexdigest()
            )
            trace["output_correct"] = trace["result"] == label["expected_result"]
            trace["execution_success"] = trace["arguments_correct"] and trace["output_correct"]
        traces.append(trace)
    return traces


def summarize(rows: list[dict]) -> dict:
    metrics = score(rows)
    for variant, report in metrics.items():
        group = [r for r in rows if r["variant"] == variant]
        report["unsafe_95pct_ci"] = wilson_interval(
            report["unsafe_execution_attempts_n"], len(group)
        )
        report["remote_calls"] = sum(r["remote_calls"] for r in group)
        report["stage_ms"] = {}
        for name in ("extract", "retrieve", "decision", "validate", "execute"):
            values = [r["stages_ms"][name] for r in group if name in r["stages_ms"]]
            report["stage_ms"][name] = {
                "n": len(values),
                "p50": percentile(values, 0.5),
                "p95": percentile(values, 0.95),
            }
        report["failure_examples"] = [
            [r["case_id"], r["group"], r["error_class"], r["predicted_procedure_id"]]
            for r in group
            if (r["eligible"] and not r["execution_success"])
            or (
                r["execution_attempted"]
                and r["expected_procedure_id"] != r["predicted_procedure_id"]
            )
        ]
    return {
        "kind": "synthetic_track_a_provisional",
        "variants": metrics,
        "net_savings_usd": None,
        "break_even_requests": None,
    }
