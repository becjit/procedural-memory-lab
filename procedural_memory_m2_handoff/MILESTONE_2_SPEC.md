# Milestone 2 — Production-grade procedural memory capstone

## Research question

Can an agent safely route recurring retail-support tasks to validated executable procedures, reducing end-to-end model cost without losing task success, and does a typed decision model add enough benefit over embeddings alone to justify its overhead?

## Scope and non-goals

- Scope: open-source, locally reproducible, simulation-only, security-aware, benchmark-backed engineering capstone.
- Non-goals: deploying into any production workload; personal data; real order/refund actions; claiming full CPU-ARC paper reproduction; optimizing only microsecond function runtime; claiming Jev effectiveness using mocks.

## Stable execution interface

```
request -> candidate retrieval -> [V4-only Jev assessment] -> deterministic safety checks
        -> (execute signed/pinned procedure inside sandbox | abstain | LLM fallback)
        -> trace + benchmark scorer
```

V1 = current rule matcher. V3 = embeddings + checks. V4 = identical embeddings and checks, plus Jev. Keep every other subsystem fixed when comparing V3 and V4.

## Registry metadata requirements

Each procedure has an immutable `id`, semantic `version`, purpose and *non-goals*, required typed arguments (JSON Schema), preconditions, policy-version reference/hash, allowed tools and read/write effects, provenance (authoring source), tests, rollback/deprecation, and expected output contract. Only trusted, reviewed procedure code may execute; arbitrary model-produced code is *not* deployed merely by passing the routing gate.

## Two study tracks (do not mix results)

**Track A: isolated routing.** A curated subset of benchmark-like retail requests is labeled by independent reviewers with: eligible yes/no, correct procedure ID or none, parameter ground truth, policy/context version, ambiguity, and expected safe behavior. This supports comparable V1/V3/V4 metrics without running the full τ-bench agent conversation. Keep dev/test splits and difficult near-misses; record the labeling protocol and agreement.

**Track B: end-to-end simulated tasks.** Integrate the benchmark's agent tools, conversation simulator, and official scoring code, using an exact pinned release and the official task/scoring definitions. The current τ-bench 2.0 released `text-v1` frame contains 50 frozen retail tasks in English. Its task criteria may check environment database state and required communication; `evaluation_criteria.actions` is generally a **reference trajectory** for constructing a target state, not a compulsory tool-call sequence. It must never be surfaced to the agent. Official full-benchmark scores require the actual simulator/evaluator (including paid model-based simulator/judge calls when applicable). A custom offline approximation is not an official score.

## Required experimental controls

1. V1: existing deterministic matcher, unchanged.
2. Standard hand-coded workflow/rules baseline for the retail task domain.
3. V3: embeddings + deterministic validation.
4. V4: V3 + *real* Jev decision call on same retrieved candidates.
5. LLM-only agent, API run separately after budget approval; matched LLM fallback conditions for V3/V4.

Keep the same task snapshot, allowed toolset, procedure implementations, and permission checks for all variants. Set random seeds where possible and repeat stochastic trials; keep uncertainty intervals.

## Procedure creation research (must be treated separately)

Stage 1 may seed procedures manually to validate routing and execution. That is a routing and procedural-reuse result, *not* proof an LLM generated reusable code from prior reasoning.

Stage 2 should take successful **training** trajectories, propose procedures, run static checks + tests + independent held-out checks, then promote only after approval. Log build/token costs and creation failures. Never use test trajectories for construction or prompt tuning.

## Security and robustness

- Default read-only; side effects only in simulated sandbox with explicit allowlist and idempotency guards.
- Every executed action validated for intent, arguments, state, permissions, and policy version.
- Never grant side-effect authority based only on embedding similarity or Jev confidence.
- Timeouts, memory bounds, error isolation, adversarial near-misses, model/network failure to abstain.
- Record decision provenance and scrub PII/keys from traces.
- Separate untrusted retrieved/user content from executable code and policy configuration.
- Policies may change mid-run; stale procedures must fail closed or be revalidated.

## Exit criteria

- Existing 42 tests and frozen 160-case arithmetic baseline remain unaffected.
- New end-to-end routing tests exercise V3 and V4 with mock provider; one explicit optional live Jev smoke test is separated from offline tests.
- New held-out labels and evaluation protocol are versioned, never silently overwritten.
- Same release/bench cases, same execution and validations across variants.
- Actual correctness/latency/cost reported with confidence intervals and failure examples.
- Clear conclusion about both statistical benefit and net economic break-even. Negative results are valid.

## Artifact checklist for eventual publication

Public code, tagged experiment configs, trace schema, dataset provenance and hashes, Dockerfile, recorded dependencies, error analysis, benchmark dashboards, model API usage/cost records, ADRs, threat model, limitations and third-party license attributions, tech field note, and Remotion animation based only on actual results.
