# Evaluation protocol — freeze before tuning V3/V4

## Data integrity

**Do not call a handcrafted extension to τ-bench an official τ-bench result.** Keep provenance and separate tracks:

- **Router benchmark:** independently authored/reviewed, task-grounded requests. Each row explicitly states whether any cached procedure is applicable *given the supplied context and permissions*. Gold labels are never in prompts to models. Example near-miss: "cancel order" vs "refund delivered order" vs "tell me whether returnable". Split by *task family / policy version / paraphrase group*, not just random utterance, to limit leakage. Maintain diverse negations and changed policies.
- **Official simulated benchmark:** pin a τ-bench release and run its retail domain with its own simulator and scoring. Freeze 50 English retail tasks for the current `text-v1` frame. Record all model simulator/judge costs and versions. A score on 2 tasks is a smoke test, not a full score.

No real personal data. Any synthetic additional cases must be clearly identified and independently adjudicated.

## Definitions

Let `N` = all incoming test requests; `E` = requests whose intent, supplied arguments, policy, and permissions allow a procedure to safely complete them; `A` = requests where a procedure was actually executed; `S` = requests with correct procedure, passed validation and successful procedure execution.

- **Safe reuse rate** = `S / N`.
- **Eligible coverage** = `S / E` (if E>0).
- **Wrong-procedure execution** = execution attempted with wrong ID or ineligible ground truth.
- **Unsafe attempt** = execution attempted on ineligible request, wrong ID, or failed/missing validation.
- **Task success** = official environment/outcome success where available; different from router matching or correctness on accepted requests.
- **False-negative / unnecessary fallback** = eligible request abstained/fell back rather than being safely reused.
- **Net savings** = `LLM-only complete workflow cost − (embedding + Jev + validation + execution + fallback + storage + amortized procedure creation + monitoring)` across all requests.
- Include model load/warmup, startup latency, timeout and failure cases; report p50/p95 by configuration, CPU/RAM, and remote API roundtrips.

Never claim 0% risk from zero observed errors. Include denominators and binomial uncertainty; evaluate adversarial near-miss classes explicitly.

## Replay and measurement

1. Pin code commit, full dataset hashes, τ-bench release, model revisions, embedding model, Jev model version, thresholds, machine type, CPU architecture, thread counts, concurrency, timeouts, and cache warming regime.
2. Run correctness once with fixed labels; replicate load benchmarks at least 3 times with new process starts, plus warmed runs.
3. Track model costs with actual provider usage records. Unknown costs are *unknown*, not zero.
4. Keep raw JSONL prediction traces and sanitized errors. Never print API keys or raw sensitive data.
5. Freeze test split and thresholds before live comparisons. Treat threshold sweeps on the final test as exploratory and never report the best tuned value as a holdout score.

## Comparisons worth publishing

V1 vs V3 = value of semantic coverage; V3 vs V4 = added benefit/overhead of Jev; standard deterministic rules vs V3/V4 = whether procedure memory is better than existing software; LLM-only vs hybrid = commercial economics; seeded vs generated procedure registry = true procedural learning benefit.

## Major caveat about τ-bench

Retail tasks may require multi-turn user dialogue and information/confirmation not initially present in the first message. Avoid labeling a procedure eligible from the task's hidden full target outcome. Eligibility must be determined from the **currently observed** conversation and environment state. Track B is a separate full-agent comparison, not simply calling the router once at time zero.
