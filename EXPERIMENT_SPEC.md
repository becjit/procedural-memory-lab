# CPU-ARC-inspired reasoning reuse — MVP experiment specification

Source: https://arxiv.org/html/2611.09891 (CPU-ARC: Agentic Reasoning Caching for on-CPU Reasoning Reuse, Belcak et al., November 2026)

## Status and scientific scope

An **independent CPU-first proof of concept** of parameterized procedure reuse. Do NOT describe it as an exact reproduction of the paper. Do NOT repeat the paper's 16–291x claim as a result of this experiment. No official implementation was verified during the initial research. The paper uses a source/builder model and a separately fine-tuned small target model; this MVP substitutes simpler routing and parameter extraction at first.

## Research question

When many requests share a reasoning pattern but vary in wording and values, when does a validated CPU-executable procedure outperform solving every request with a frontier LLM in accuracy, p50/p95 latency and amortized cost? Where does reuse fail or route incorrectly?

## Experimental arms

A. **LLM every time**: solve each test request independently with the configured source model. Make this an optional paid run; use a mock adapter during development, but NEVER report mock data as model performance.

B. **Exact-answer cache**: cache by exact normalized request. Its low reuse rate on reparameterized inputs is a useful control; never return an answer for merely similar inputs.

C. **Procedure cache**: route to an eligible problem family; extract typed parameters; execute a *prevalidated* function in a sandbox or tightly allowlisted function registry; otherwise abstain/fallback. Record the full routing and execution trace.

D. **Optional generated-procedure construction**: from a seed problem, an externally provided reasoning summary/solution and a verified expected answer, use an LLM *once* to propose a parameterized procedure. Require deterministic property tests, type checks and human review before registering it. Never execute arbitrary LLM-generated Python without isolation. Measure and attribute build cost separately. This stage matters: without it, C is only a handcrafted procedure-caching demonstration.

## Initial task families

1. Number of positive divisors for a positive integer (paper introduction's motivating example).
2. Ideal gas law numerical calculation with explicitly specified units, subject to dimensional consistency (paper Appendix A).
3. Combination-count problems, e.g., choose k of n, with strict constraints.

Start with one family end-to-end, then add others. Use independent gold answer oracles (not the same function instance used by the procedure cache). Explicitly test close non-matches: 'sum of divisors' instead of 'number of divisors'; a unit conversion request instead of ideal gas pressure; permutations instead of combinations.

## Test data and split

- Create 10–20 development examples per family and 100+ frozen held-out cases in total.
- Include three perturbation types: (i) wording only, (ii) parameters only, (iii) both; include near-miss negatives.
- Record random seeds, data version, generator code, and task-family labels. Do not claim a test is held-out if its exact answer or paraphrase was used to tune routing, thresholds or procedure logic.
- Avoid training/test leakage; ideally add a separately written manual audit set.

## Metrics (report by variant and by task family)

- Overall exact correctness; correctness conditioned on cache hit; route-to-wrong-family rate and false-positive hits; fallback rate; coverage.
- p50/p95 end-to-end latency and per-stage timings: router, extraction, CPU execution, fallback/model.
- Tokens, billed source-model cost, builder cost, retrieval/extraction cost, cost/request, and estimated break-even requests (include cache construction and misses). No invented prices or measured results.
- Peak RSS memory, CPU utilization, reproducible environment metadata.
- Counterexamples with request, predicted family, extracted arguments, output and gold label.
- Confidence intervals where practical; at minimum describe dataset size and uncertainty.

## Runtime and infrastructure

- Python 3.11+, pytest, CLI, Dockerfile + optional Docker Compose; CPU-only by default, no GPU dependencies.
- Minimal dependencies first; try lexical/regex route then a CPU embedding route as an optional ablation.
- Optional API via environment variable read locally (do not print, commit, or send keys into logs). Do not make paid API calls without a deliberate CLI flag.
- All generated code restricted to a safe subprocess with resource, network and file-system limits, or approved allowlisted implementations.
- Output in artifacts/<timestamp-or-run-id>/: config.json, dataset_manifest.json, predictions.jsonl, metrics.json, failure_analysis.md, environment.json, and README with exact reproduction commands.
- Start on Mac; when stable, build an OCI image and use the existing disposable Hetzner strategy for a clean CPU benchmark.

## Acceptance criteria for first milestone

1. `docker build` and local `pytest` complete successfully.
2. One task family implemented through all three no-paid-API arms (B/C and a clearly marked stub for A).
3. Fixed test manifest, test reports and negative routing examples exist.
4. Procedure cache safely abstains on unsupported tasks; never evaluates raw untrusted input as Python.
5. Metrics emit actual timings and status, with no fake LLM performance or cost data.
6. Optional API experiment is behind an explicit opt-in flag; source model can be selected from config.

## Future second milestone

Run a small real source-model baseline, construct one generated procedure, compare over same frozen test set. Then add a smaller local model for extraction or routing and compare size vs quality/latency. Only evaluate GPUs after this CPU run produces meaningful failure cases.
