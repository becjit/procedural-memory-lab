# Procedural Memory — Milestone 2 Codex handoff

> **Archived design brief.** These files are the original Milestone 2 brief and Codex
> prompt, kept for provenance. Paths below are as written at the time. The scorer and
> its tests still live in [`procedural_memory_m2_handoff/`](../../../procedural_memory_m2_handoff/),
> because frozen runs pin that path by hash.

**Status:** implementation brief plus a runnable, dependency-free results scorer. Not an implementation of V3, V4, or a completed benchmark.

This package is intended to be copied into your **existing** CPU-ARC repository. Codex should inspect that repository and extend it; do not replace the existing V1 baseline or alter its 160-case frozen dataset.

## Included

- `CODEX_START.md`: ready-to-paste Codex instruction.
- `MILESTONE_2_SPEC.md`: architecture, scope, interfaces, security, acceptance criteria.
- `EVALUATION_PROTOCOL.md`: benchmark integrity, leakage safeguards, metrics, run discipline.
- `schemas/procedure.schema.json`: example metadata contract for a procedure registry.
- `schemas/trace.schema.json`: example contract for one evaluation trace.
- `configs/experiment.example.yaml`: illustrative configuration, not automatically wired to your existing CLI.
- `tools/score_results.py`: **executed and tested** standard-library evaluation scorer for JSONL traces.
- `tests/test_score_results.py`: unit tests for the scorer.
- `examples/sample_results.jsonl`: illustrative scorer inputs, **not actual experimental results**.

## Quick check (runs without installing anything)

```bash
# from the repository root
python3 -m unittest discover -s procedural_memory_m2_handoff/tests -v
python3 procedural_memory_m2_handoff/tools/score_results.py docs/design/milestone-2/examples/sample_results.jsonl --output /tmp/m2_sample_metrics.json
```

## Boundaries

- No production workloads or real customers.
- No live paid API calls unless explicitly enabled and approved.
- No deployment, Docker builds, or cloud instance provisioning performed by this package.
- τ-bench retail is a *simulation*, not production traffic. Clearly distinguish an independently labeled router sub-benchmark from official τ-bench end-to-end task success.

## Primary references

- CPU-ARC: https://arxiv.org/abs/2611.09891
- Current τ-bench repo: https://github.com/sierra-research/tau2-bench
- τ-bench evaluation semantics: https://github.com/sierra-research/tau2-bench/blob/main/docs/evaluation.md
- τ-bench run instructions: https://github.com/sierra-research/tau2-bench/blob/main/docs/running-the-benchmark.md
- Official Jev Python quickstart: https://docs.typesafe.ai/introduction/quickstart
