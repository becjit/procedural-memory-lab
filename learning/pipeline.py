"""Write-once candidates. Recheck the exact snapshot before activating it."""

import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns

from canary.guard import Journal
from pilot.contracts import digest

from .builder import ID, ROOT, Builder, check, manifest, render
from .evaluation import CASES, HELD, VALIDATION, economics, evaluate, validate_cases
from .runtime import interpret
from .source import SAVED, capture, require

DEFAULT = ROOT / "procedures/generated" / ID
LIVE = DEFAULT / "v2"


def write(file, value):
    with file.open("x", encoding="utf-8") as stream:
        stream.write(
            value
            if isinstance(value, str)
            else json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )


def bounded_text(file, limit):
    require(
        not file.is_symlink() and file.is_file() and file.stat().st_size <= limit,
        "invalid artifact file",
    )
    return file.read_text()


def read(file):
    if not file.exists():
        raise FileNotFoundError(file)
    return json.loads(bounded_text(file, 1_000_000))


def implementation():
    return {
        p.name: sha256(p.read_bytes()).hexdigest()
        for p in sorted(Path(__file__).parent.glob("*.py"))
    }


def build(path, builder: Builder, trace=SAVED, task="25", turn=2):
    start = perf_counter_ns()
    source = capture(trace, task, turn)
    require(
        source["action"]["arguments"]["order_id"] not in set(HELD) | set(VALIDATION),
        "source overlaps holdout",
    )
    if builder.name == "opus":
        require(path == LIVE and trace.resolve() == SAVED.resolve(), "paid scope")
    path.mkdir(parents=True, exist_ok=False, mode=0o700)
    journal = Journal(path)
    journal.write("candidate", source=source)
    evidence = {k: source[k] for k in ("request", "action", "observation", "answer")}
    usage = {
        "calls": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "estimated_usd": 0,
        "billed_usd": None,
        "provider_summary": {"status": "not_applicable", "summaries": []},
    }
    try:
        spec = builder.propose(evidence, journal, usage)
        journal.write("proposal", spec=spec)
        check(spec, source)
        code = render(spec)
        write(path / "procedure.py", code)
        write(path / "manifest.yaml", manifest(spec, source, path.name, "pending"))
        (path / "tests").mkdir()
        write(path / "tests/cases.json", {"records": VALIDATION, "cases": CASES})
        provenance = {
            "source": source,
            "implementation_sha256": implementation(),
            "builder": builder.name,
            "usage": usage,
            "spec": spec,
            "decisions": [
                {
                    "step": "select",
                    "reason": "Successful graded V3 fallback with matching tool and prompt receipts.",
                },
                {"step": "generalize", "reason": spec["explanation"], "origin": builder.name},
                {
                    "step": "limit",
                    "reason": "Allow only the verified order argument and one read-only projection.",
                },
            ],
            "construction_ms": (perf_counter_ns() - start) / 1e6,
        }
        write(path / "provenance.json", provenance)
        journal.write("built", usage=usage, construction_ms=provenance["construction_ms"])
    except Exception as error:
        journal.write("rejected", error=type(error).__name__, usage=usage)
        write(
            path / "rejection.json",
            {
                "accepted": False,
                "stage": "construction",
                "usage": usage,
                "error": type(error).__name__,
                "elapsed_ms": (perf_counter_ns() - start) / 1e6,
            },
        )
        raise


def snapshot(path, status):
    require(not (path / "rejection.json").exists(), "rejected candidate")
    provenance = read(path / "provenance.json")
    require(provenance["implementation_sha256"] == implementation(), "implementation changed")
    if provenance["source"]["trace_id"].startswith("opus-55-canary-v1-live/"):
        require(provenance["source"] == capture(), "source changed")
    spec, source = provenance["spec"], provenance["source"]
    check(spec, source)
    meta = read(path / "manifest.yaml")
    code = bounded_text(path / "procedure.py", 4096)
    require(meta == manifest(spec, source, path.name, status), "manifest mismatch")
    require(interpret(code) is True and code == render(spec), "program mismatch")
    cases = read(path / "tests/cases.json")
    require(digest(cases) == digest({"records": VALIDATION, "cases": CASES}), "test mismatch")
    fingerprint = digest([manifest(spec, source, path.name, "validated"), code, provenance, cases])
    return (meta, code), fingerprint, provenance


def validate(path):
    require(not (path / "validation.json").exists(), "already assessed")
    start = perf_counter_ns()
    report = {"accepted": False, "results": [], "api_cost_usd": 0}
    try:
        artifact, key, _ = snapshot(path, "pending")
        report.update(candidate_digest=key, results=validate_cases(artifact))
        require(all(row["passed"] for row in report["results"]), "failed validation")
        report.update(accepted=True)
    except Exception as error:
        report["reason"] = str(error) if type(error) is ValueError else type(error).__name__
        raise
    finally:
        report["elapsed_ms"] = (perf_counter_ns() - start) / 1e6
        write(path / "validation.json", report)
        if not report["accepted"]:
            write(path / "rejection.json", report)
    meta = {**artifact[0], "validation_status": "validated"}
    tmp = path / "validated.yaml"
    write(tmp, meta)
    tmp.replace(path / "manifest.yaml")
    return report


def checked(path):
    report = read(path / "validation.json")
    artifact, key, provenance = snapshot(path, "validated")
    require(
        report["accepted"] is True
        and report["candidate_digest"] == key
        and len(report["results"]) == len(CASES)
        and all(r["passed"] for r in report["results"]),
        "missing validation evidence",
    )
    record = {
        "id": ID,
        "version": path.name,
        "candidate_digest": key,
        "validation_digest": digest(report),
    }
    return artifact, record, provenance, report


def register(path):
    artifact, record, _, _ = checked(path)
    # A candidate can supply forged metadata. Re-run the trusted suite before activation.
    require(all(r["passed"] for r in validate_cases(artifact)), "revalidation failed")
    write(path / "registry.json", record)
    return record


def active(path):
    artifact, record, provenance, report = checked(path)
    require(read(path / "registry.json") == record, "registry mismatch")
    return artifact, provenance, report


def reuse(path):
    artifact, provenance, report = active(path)
    rows = evaluate(artifact)
    write(path / "reuse.jsonl", "".join(json.dumps(row) + "\n" for row in rows))
    require(all(r["passed"] for r in rows), "held-out failure")
    source = provenance["source"]
    write(
        path / "reasoning.json",
        {
            "source_trace_id": source["trace_id"],
            "source_provider_summary": source["provider_summary"],
            "builder_provider_summary": provenance["usage"]["provider_summary"],
            "builder": provenance["builder"],
            "source_observations": {
                "request": source["request"],
                "v3_candidate": source["recorded_turn"]["route"]["predicted_procedure_id"],
                "rejection": source["recorded_turn"]["route"]["error_class"],
                "tool": source["action"],
                "response": source["observation"],
                "answer": source["answer"],
            },
            "construction_decisions": provenance["decisions"],
            "accepted_after_checks": [r["case"] for r in report["results"] if r["passed"]],
            "reuse_decisions": [
                {
                    "request": r["request"],
                    "before": r["before"]["route"]["error_class"],
                    "after": r["after"]["route"]["outcome"],
                    "reason": r["after"]["route"]["error_class"]
                    or "Highest-ranked generated entry passed policy, intent, ownership and output checks.",
                    "scores": r["after"]["route"]["candidates"],
                    "fallback": r["after"]["fallback"],
                    "answer": r["after"]["answer"],
                }
                for r in rows
            ],
        },
    )
    metrics = economics(rows, provenance, report)
    write(path / "economics.json", metrics)
    return metrics
