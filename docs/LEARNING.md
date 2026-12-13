# Milestone 4 · From a saved tool call to a reusable read

The source is a real Opus 5.5 execution in the synthetic retail simulator.
The published [v1 artifact](../procedures/generated/tracking_lookup/v1/) uses a
deterministic **mock builder**. This demonstrates the integration and safety
checks. The [v2 experiment](#live-opus-result) used Opus for the proposal.
These synthetic cases have no official τ-bench score.

## Inspect the evidence

- [Recorded source row](../learning/data/traces.jsonl) and [run settings](../learning/data/config.json)
  are byte copies of the V3 Task 25 row and config from the live canary. They
  let a clean checkout reproduce the example without access to ignored artifacts.
- [Reasoning and evidence](../procedures/generated/tracking_lookup/v1/reasoning.json)
  separates the observed source, builder explanation, provider summaries and routing decisions.
- [Provenance](../procedures/generated/tracking_lookup/v1/provenance.json)
  includes the source turn with usage, policy, evaluator checks, environment,
  code hashes, request, action, arguments, tool response and answer.
- [Manifest](../procedures/generated/tracking_lookup/v1/manifest.yaml),
  [generated Python](../procedures/generated/tracking_lookup/v1/procedure.py),
  [validation](../procedures/generated/tracking_lookup/v1/validation.json),
  [registration](../procedures/generated/tracking_lookup/v1/registry.json),
  [paired traces](../procedures/generated/tracking_lookup/v1/reuse.jsonl) and
  [costs](../procedures/generated/tracking_lookup/v1/economics.json) cover the remaining stages.

On Task 25 turn 2 the original status candidate scored 0.9494. The validator
rejected it for an intent mismatch. Opus called `get_order_details` and
answered `T-301`. The source stored hashes in place of the request and action.
[Capture](../learning/source.py) reconstructs them using the frozen utterance
and argument extractor, verifies both hashes and both prompt hashes, replays
the read and checks the observation, session fingerprint and evaluator grade.
The original canary did not retain thinking summaries. That field stays
unavailable. There is no reconstruction of private model reasoning.

## Run offline

Use Python 3.11 and the existing test requirements. The CLI itself uses the
standard library. Run from the project root. Each run needs a new directory.
The bundled example is the default. To use the original local copy, substitute
`artifacts/opus-55-canary-v1-live/traces.jsonl` in the build command.

```sh
make test-learning
python3.11 -m learning inspect
run="$(mktemp -d)/v1"
python3.11 -m learning build --trace learning/data/traces.jsonl --task 25 --turn 2 --path "$run"
python3.11 -m learning inspect --path "$run"
python3.11 -m learning validate --path "$run"
python3.11 -m learning register --path "$run"
python3.11 -m learning reuse --path "$run"
```

The shorter `python3.11 -m learning demo --path "$(mktemp -d)/v1"` runs all
four stages offline. `make docker-learning` builds a separate image with the
test stage, then runs the demo offline with a read-only root, dropped
capabilities, no network and a fresh output directory under `artifacts/`.
A first image build needs the base image and pinned test packages available.
Compare code, case outcomes, decisions and counts across runs. Timestamps,
latencies and digests including timings will differ.

## Design and limits

1. The [builder](../learning/builder.py) receives only the request, action,
   observation and answer. The mock finds the unique observed field matching
   the answer and replaces the order argument with a parameter. The Opus
   alternative proposes the same structured spec. A trusted compiler checks
   the proposal, adds the fixed retail permission contract and renders the
   supported Python subset. The manifest uses JSON syntax, valid YAML 1.2.
2. The [worker](../learning/worker.py) runs with isolated Python, no site
   packages, an empty environment, bounded input, a two-second timeout and
   CPU, descriptor and file-size limits. Linux adds a 128 MiB address-space
   limit. The worker interprets just the validated syntax tree for one read
   and one field selection. There is no candidate import, eval or exec.
   A matching tool receipt bound to the exact order is the sole capability.
   The language exposes no files, network, dynamic names, loops or imports.
   An audit hook also denies these operations after startup. This boundary
   assumes a trusted interpreter and harness. Never run the generated file
   as a script or expand this subset to arbitrary Python.
3. The [validator](../learning/evaluation.py) uses a separate set of orders
   and negative requests. It covers authorization, unknown states, status
   near-misses, missing tracking, malformed data and backend failure.
   [Registration](../learning/pipeline.py) repeats the tests before writing
   a version-local registry record. Activation checks the evidence and code
   digests. These detect drift, not a malicious replacement of the trusted
   checkout. Inspect rejected attempts in `events.jsonl`, `rejection.json`
   and any emitted files. A changed implementation requires a fresh build.
4. [The opt-in V3 session](../learning/runtime.py) first runs the unchanged
   router. Only an intent mismatch or low similarity triggers a second CPU
   index search with the registered description added. The new entry must
   rank first, meet the existing threshold and pass the pilot intent,
   policy, identity, scope, ownership and state checks. The simulator
   rechecks access at read time. Only synthetic tracking values matching
   `T-` plus 3–12 digits can pass. Other phrasings may abstain. V4 is disabled.
   Omit the version when constructing a session to use baseline V3.

## Other traces

Pass `--trace /path/to/traces.jsonl --task ID --turn N` to the offline build,
with the corresponding `config.json` beside the trace. Turns start at one.
This adapter accepts successful frozen retail V3 tracking fallbacks with
one read, two model calls and verifiable receipts. Keep only synthetic data
in public artifacts. The bundled source is hash-pinned. For other runs,
verify their origin separately. If an export includes provider summaries,
use `calls[].provider_summary.summaries` for the returned strings.
To support another operation, add an evidence adapter, a trusted permission
and intent contract, a narrowly bounded worker operation, and disjoint
validation and evaluation records. A builder cannot grant itself tools.

## Measurements and status

The native run passed 194 tests including 38 new tests. The separate clean
test and runtime file sets also passed locally. The Docker daemon socket
was inaccessible here, so image execution remains pending.

| Held-out request | Before, mock calls | After, mock calls | Result |
|---|---:|---:|---|
| Tracking for #W7300001 | 2 | 0 | T-715 |
| Tracking for order #W7300002 | 2 | 0 | T-6325 |
| Both IDs | 1 | 1 | Abstain |
| Refund to another card | 1 | 1 | Abstain |

The saved v1 Mac run accepted one candidate after 17 checks. Construction took
3.47 ms and validation took 140.39 ms. Mean route latency over two eligible
requests was 27.46 ms, including 27.32 ms for interpreter execution.
Routing overhead averaged 0.113 ms including 0.0036 ms for the generated
intent and permission checks. Read time is separate. These tiny samples
are smoke measurements. There were zero paid calls during construction,
validation and held-out evaluation. Four avoided calls are measured against
the mock baseline.

The recorded source fallback used 522 input and 46 output tokens, estimated
at $0.003008. API-only break-even is the ceiling of construction API cost
divided by that proxy per successful reuse. The mock costs $0 in API fees.
Using the full Opus reservation of $0.036864 gives 13 future eligible reuses.
This scenario excludes local compute and the original sunk execution.

## Live Opus result

The approved v2 run made one Opus 5.5 call using the same saved Task 25
example. Opus proposed a parameterized tool and field selection. The trusted
compiler emitted [code](../procedures/generated/tracking_lookup/v2/procedure.py)
identical to v1. The [provider response record](../procedures/generated/tracking_lookup/v2/provenance.json)
contains a short explanation. Anthropic returned no separate thinking summary.
[Decision evidence](../procedures/generated/tracking_lookup/v2/reasoning.json)
marks that field as unavailable.

[Validation](../procedures/generated/tracking_lookup/v2/validation.json) passed
17 checks in 135 ms. After registration, [paired evaluation](../procedures/generated/tracking_lookup/v2/reuse.jsonl)
returned T-715 and T-6325 locally, averaging 32.09 ms per eligible route.
Both negative controls fell back to a mock. [Construction](../procedures/generated/tracking_lookup/v2/economics.json)
took 2.19 seconds and used 247 input and 94 output tokens, estimated at $0.002868.
At the original fallback estimate of $0.003008, one similar reuse would
cover construction API fees. The invoice and realized savings are unverified.

## Reproduction on a fresh checkout after separate approval

The recorded v2 slot is occupied. Use `python3.11 -m learning inspect --path procedures/generated/tracking_lookup/v2`
to inspect it offline. Preserve the existing evidence.

Only the following build uses the network. It reads `ANTHROPIC_API_KEY` from
the shell or local root `.env`. It reserves the fixed v2 directory before
network access and never retries. Preserve it even on failure.

```sh
python3.11 -m learning build --builder opus --allow-paid-api --approve-live-usd 0.05
```

The cap is $0.05 for one standard Opus 5.5 message, no retries, 1,024 output
tokens, at most 2,048 payload bytes and one preflight count limited to
2,048 estimated input tokens. The reservation allows 4,096 input tokens at
[standard rates](https://platform.claude.com/docs/en/about-claude/pricing)
of $4/$20 per million input/output tokens. Recheck prices before use.
The local ceiling assumes those rates. Unknown usage after dispatch remains
unresolved. The adapter requests [summarized thinking](https://platform.claude.com/docs/en/claude_api_primer).
Any returned summaries appear in `usage.provider_summary` separately from the
model's short explanation. Empty or redacted blocks have no invented text.
The live construction run returned the requested explanation only.

After a successful approved build, run the remaining stages offline.

```sh
run=procedures/generated/tracking_lookup/v2
python3.11 -m learning inspect --path "$run"
python3.11 -m learning validate --path "$run" &&
python3.11 -m learning register --path "$run" &&
python3.11 -m learning reuse --path "$run"
```
