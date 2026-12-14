# Codex prompt — Milestone 2

You are working in my existing CPU-ARC procedural-memory PoC repository. **Audit the repository first** and read `MILESTONE_2_SPEC.md` and `EVALUATION_PROTOCOL.md` from the handoff package. Existing milestone 1: 42 Docker tests passed; 160 frozen arithmetic cases; 320 predictions/traces matched across native Mac and Docker; the current rules baseline had 80% overall accuracy and 73.33% eligible coverage on those cases. These figures are a regression reference, not a retail benchmark result. Verify against the repo's actual artifacts, and report any mismatch.

**Objective:** extend the project into a publishable, production-grade *capstone* in a **simulated retail workflow**. This is not authorized for any real production integration.

Deliver V3 and V4 in ONE milestone, not separate development projects:
- V3: CPU embedding candidate retrieval (top-k) + typed parameter extraction + deterministic applicability / policy checks + sandboxed procedure execution.
- V4: same retrieval and validation, but invoke TypeSafe Jev as a typed decision step on the retrieved candidates; provide a `none`/abstain path and score/decision diagnostics. Jev must not bypass deterministic validation.
- V1: preserve the current rules baseline; include a conventional rule/workflow baseline and, when expressly enabled, LLM-only and LLM-fallback variants. All should share simulator fixtures and the evaluation contract.

**First working vertical slice:**
1. Inspect the existing test infrastructure and update no existing frozen tests. Add a dedicated `m2/` module or equivalent that fits the repo's conventions.
2. Design a small versioned procedure registry for retail tasks after reading the actual benchmark policy and simulator tool schemas. Start with **read-only** actions (e.g. checking order state and calculating eligibility); do not invent a retail return policy. All write operations must be restricted to the benchmark simulator and have explicit permission and replay guards.
3. Create an evaluation adapter for an independently reviewed routing sub-benchmark. Use training/development requests to design procedures and thresholds. Keep evaluation tasks unseen. Never use test gold actions, end states or grader artifacts as router inputs.
4. Build embeddings on CPU, use a locally cached model where possible; benchmark its true model-loading and routing overhead. Use a test double for offline CI.
5. Implement Jev using the **current TypeSafe official documentation**, package `typesafe-sdk`, `TYPESAFE_API_KEY`, `TypeSafeClient.system_one`, `Choice`, optional companion `Noul`. Wrap it behind a `DecisionProvider` interface. Provide a mock that NEVER gets counted as a live Jev benchmark result. Default Jev calls OFF and fail closed when credentials/access are missing.
6. Implement typed parameter extraction and deterministic checks. Similarity and Jev confidence are *not permissions*. Unknown inputs / expired policy / ambiguous parameters must abstain or fall back without any side effect.
7. Emit one standardized JSONL trace per attempted request (see trace schema); add a compact metrics report via `tools/score_results.py` or equivalent.
8. Tests: correct routing, paraphrases, near-misses, unsupported intents, policy changes, incorrect arguments, unknown procedures, ambiguous requests, denied permissions, replay/idempotency, timeouts, Jev errors, and no-secret logging. Golden fixtures must not be rewritten on model runs.
9. Preserve Docker parity with the Mac; pin repo version, benchmark release/version, model weights/revision, thresholds, and dataset hashes. Add Makefile commands or equivalent for fast offline smoke tests.
10. Produce `MILESTONE_2_PROGRESS.md` listing what was actually implemented and executed, precise commands, tests passed, resource usage, and gaps. Do not fabricate results.

**Run policy:** local CPU first. No cloud provisioning, paid model requests, automatic publishing, or production systems. A mocked Jev integration is not sufficient to conclude whether V4 beats V3. Ask before spending or calling Jev live.

**Stop condition for this first pass:** green local and Docker tests, complete V3 routing path with a genuinely loaded CPU embedding model (if dependencies can be downloaded), and a fully tested V4 adapter that can be activated later. Do not claim official τ-bench task success until the full simulated end-to-end benchmark and official evaluator have been run.
