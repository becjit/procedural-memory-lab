# Evaluation architecture

The [runner](../pilot/runner.py) depends on [protocols](../pilot/contracts.py).
The CLI is the composition point. It selects the retail adapter, an LLM
transport, an independent Jev decision provider, shared configuration and a
metrics function. The existing arithmetic CLI and M2 modules remain unchanged.

```text
frozen inputs                 private labels
     |                             |
 load tasks                        |
     |                             |
 for each task x mode              |
     +-- reset + compare state     |
     +-- observe a turn            |
     |     +-- LLM only --------+  |
     |     +-- M2 CPU retrieval |  |
     |           +-- V4 choice  |  |
     |           +-- validation |  |
     |           +-- abstain ---+  |
     |           |              |  |
     |      isolated read   bounded model/tool loop
     |           |              |  |
     +-- record visible result -+  |
     +-- grade after the episode <-+
     +-- aggregate and export
```

The retail adapter instantiates a fresh router, read scope and order snapshot
for each pair. Only the embedding index, settings and provider call budgets
are shared. Initial fingerprints include ownership, order states, tracking
and policy. The runner refuses mismatched starting states. Request IDs are
unique within each simulated session. Scripted turns share the environment.
Each model prompt contains only its current request, instructions and this
turn's previous tool observations. Hidden future turns and labels stay out.

M2 controls typed extraction, retrieval, intent validation, procedure execution
and replay prevention. V4 inserts Choice over retrieved candidates. A model
decision grants no permission. The fallback cannot call procedure code. It can
request only a typed read of the observed order via the simulator. The simulator
checks intent, argument binding, policy, authentication and ownership again.
Tracking illustrates a permitted read beyond the cached functions. Both paths
exclude writes. The mock uses deterministic rules to drive the interface.
Its successes do not estimate the quality of Claude or Jev.

The [provider layer](../pilot/providers.py) retries a bounded set of explicit
transient HTTP responses using exponential delays. A transport timeout may
already have incurred cost and is terminal. A retry repeats the model request
with the same observations and never replays the preceding tool operation.
An unsuccessful attempted procedure is terminal. An abstention before execution
can fall back. Tool denial, malformed actions and the step limit stop a task
unless the simulator returned a normal access-refusal observation. Results
remain available for other tasks.

## Adding another benchmark

1. Implement `Benchmark.load()` with immutable tasks containing unique IDs and
   public turns. Freeze the source version, selection, state and grading file
   hashes. Keep expected outcomes inside the evaluator. This runner directly
   supports scripted sequential turns. Use a native episode driver for dynamic
   conversations or upstream judges.
2. Build `reset(task, mode)` to return a new isolated environment. Include all
   decision-relevant initial state in `fingerprint()`. Never share mutable
   tool or replay state across modes.
3. Implement `Environment.route(turn, request)` for the hybrid arms. Supply the
   routing trace fields used by the runner, including execution_attempted,
   validation_passed, execution_success and result. Keep the same authorization
   semantics for any model tool call. Implement `execute` with a narrow tool
   allowlist and validated arguments. Only return observations safe for logging
   and model input. Implement `accept` to restrict model outputs.
4. Implement `evaluate` after the episode. Preserve the benchmark's reward
   definition. If using the provided metrics, return task_success and one
   check per observed turn with correct, eligible, route_correct, safe_reuse
   and unsafe_attempt. Otherwise inject a domain-specific metrics callable
   and serializer. Do not infer eligibility from private future state.
5. Compose the objects and pass them to `run(benchmark, model, settings, metrics)`.
   Add a CLI selection only after the adapter passes a paired reset check,
   label isolation, mock integration and failure tests. The executable
   [counter example](../pilot_tests/test_runner.py) uses a different tool,
   mutable simulated state and a custom metrics function.
6. To add a provider, implement `Model.complete(Prompt) -> Reply` and expose
   name and remote. Use `{"tool": name, "arguments": {...}}` or
   `{"answer": value}`. Include measured usage when available, reject invalid
   data and use only fixed public error codes. Preserve opt-in controls,
   retry semantics and call ceilings. Do not emit raw model text to traces.

The [τ-bench reference](../pilot/tau.py) keeps turn orchestration and reward
calculation upstream. The [pilot guide](PILOT.md) documents the source pins,
read-only verification, native boundary and limits of the local harness.
