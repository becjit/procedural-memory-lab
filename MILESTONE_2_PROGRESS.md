# Milestone 2 · Simulated retail routing

Local verification on 13 December 2026 used CPython 3.11.11 on macOS ARM64.
The experiment runs on synthetic requests and read-only order fixtures. It
does not measure official τ-bench task success. No paid requests, cloud
provisioning, customer data, write tools or production connections were used.

## Finding

**V3 matched the full deterministic workflow on this small sample.** Both
answered 11 of the 12 eligible audit requests. The deterministic gate is
strong enough to identify the procedure by itself. The embedding layer can
filter or reorder candidates but cannot extend that gate's vocabulary.
There is no demonstrated benefit over that workflow here. A live comparison
would need new independent labels and a separately approved budget.

| Variant | Dev safe / eligible | Audit safe / eligible | Audit safe / all | Audit p50 / p95 ms |
| --- | ---: | ---: | ---: | ---: |
| Canonical retail rules | 6/12 | 0/12 | 0/24 | 0.011 / 0.021 |
| Full deterministic workflow | 12/12 | 11/12 | 11/24 | 0.110 / 28.853 |
| V3 trained CPU encoder | 12/12 | 11/12 | 11/24 | 0.186 / 25.101 |
| V4 mock, wiring check only | 12/12 | 11/12 | 11/24 | 0.207 / 25.749 |

The [audit report](artifacts/m2-audit-1/metrics.json) gives V3 eligible
coverage of 91.7% (95% Wilson interval 64.6–98.5%) and safe reuse of 45.8%
(27.9–64.9%). V3 attempted no unsafe executions in 24 requests (0–13.8%).
The sample is small and shares templates. The intervals are descriptive.
A false status prerequisite is a valid answer to an eligibility question.

[Audit trace](artifacts/m2-audit-1/traces.jsonl) `audit-04` asks how far
along the order is. V3 selected status. The complete sentence failed the
deterministic check, so the simulator did nothing. The grammar remains frozen
for this version. Ineligible requests include a different user's order, stale
policy, revoked reads, ambiguous IDs, negations and attempted changes.

p50 and p95 include abstentions and use the handoff scorer's interpolation.
On audit, V3 had 22 retrievals (median 0.062 ms) and 11 isolated executions
(median 23.782 ms). Launching the worker dominates successful reads. Thirteen
abstentions make the overall median much lower. The differing medians between
dev and audit mainly reflect the mix of executions and abstentions.

## Reproduce

From the repository root with Python 3.11 and the test pins installed, run

```sh
python3.11 -m pip install -r requirements-test.txt
make test
make smoke
make loads
make audit
make docker-m2
```

The standard library suffices for frozen CPU inference. The existing
Milestone 1 CLI and Dockerfile remain separate. The [M2 Dockerfile](Dockerfile.m2)
pins the Python image digest and runs tests without network after dependency
installation. The Make target starts a read-only offline container with one
CPU and 512 MiB, creates a native comparison run and checks the traces with
[verify_m2.py](tools/verify_m2.py). The comparison excludes timing, checks
candidate order and allows floating-point roundoff in cosine scores.

These commands produced the recorded native results. Choose unused run IDs
for a repeat. Both benchmark CLIs refuse to overwrite existing run directories.

```sh
python3.11 -m cpu_arc --run-id m1-after-m2 --repeats 30
for i in 1 2 3; do python3.11 -m m2 --run-id "m2-dev-$i"; done
python3.11 -m m2 --split audit --run-id m2-audit-1
python3.11 tools/verify_m2.py artifacts/m2-dev-1 artifacts/m2-dev-3
python3.11 procedural_memory_m2_handoff/tools/score_results.py artifacts/m2-audit-1/traces.jsonl
```

- [99 tests passed](artifacts/m2-verification/tests.txt), including 42 existing
  tests, 51 new tests and six handoff scorer tests. The frozen 160-case
  arithmetic verifier passed. All 320 untimed Milestone 1 traces matched the
  earlier native and Docker artifacts. The original procedure still scored
  80% overall and 73.33% on eligible questions.
- Three fresh processes each indexed three descriptions, warmed once and
  scored the same 24 dev requests once per arm. All 96 untimed traces matched
  across repeats. All 384 traces from those runs and the audit, plus registry
  records, passed the handoff JSON schemas locally using jsonschema 4.23.0.
  The supplied scorer reproduced the core metrics.
- [Run 1](artifacts/m2-dev-1/environment.json), [run 2](artifacts/m2-dev-2/environment.json)
  and [run 3](artifacts/m2-dev-3/environment.json) measured 0.495–0.504 ms to
  load the weights, 0.126–0.132 ms to index, 0.031–0.035 ms to warm up and
  5.29–5.98 ms from main entry to ready, excluding interpreter and import time.
  V3 took 282–291 ms wall and 255–262 ms CPU per dev pass, about 90–91% of one
  core including child CPU. Parent peak RSS was 25.2–25.5 MiB. Worker peak RSS
  was about 13.1 MiB. Peaks are process high-water marks across arms.
- **Docker verification passed.** `make docker-m2` verified the 160 frozen
  arithmetic cases and passed all 99 tests inside the image build. The
  [Linux ARM64 container](artifacts/m2-docker-20261213T071846Z/metrics.json)
  matched the [paired Mac run](artifacts/m2-docker-20261213T071846Z-native/metrics.json)
  on 96 offline traces across four variants and 24 development cases.
  Both runs recorded zero remote calls and zero unsafe attempts. V3 served
  12/12 eligible requests on each platform. Its p50/p95 latency was
  33.11/75.35 ms in Docker and 17.41/42.81 ms on the Mac. These timings
  describe one paired run. The separate audit split was measured on the Mac.

## Implementation and boundaries

### Retrieval and decisions

[Training](m2/train.py) used 46 synthetic phrases, four groups including
out-of-scope examples, seed 7331 and PyTorch 2.6.0 on one CPU thread.
A supervised contrastive loss learns word vectors and a projection. The
[CPU encoder](m2/embedding.py) loads the frozen JSON weights, averages known
24-dimensional word vectors, applies a learned projection and tanh, and
normalizes the 16-dimensional result. Unknown-only queries yield zero vectors.
There was no cached pretrained sentence model and downloads were unavailable.
This small, domain-trained encoder has a limited vocabulary and ignores word order.

For a local training check with torch 2.6.0 installed, run

```sh
tmpdir=$(mktemp -d)
python3.11 -m m2.train "$tmpdir/encoder.json"
cmp m2/data/encoder.json "$tmpdir/encoder.json"
```

A second local training run produced the same SHA-256. Training refuses to
overwrite an existing file. Inference uses the pinned weights even if training
on a different machine would produce numerical differences.

[The router](m2/router.py) masks one typed order ID before retrieval, ranks
all three procedure descriptions by cosine similarity and keeps two. A score
below 0.50 abstains. The canonical rules arm accepts three literal forms.
The full workflow uses all deterministic intent checks directly. V3 selects
the top candidate. V4 can select either retrieved procedure or none, with
a minimum confidence of 0.70 and the same similarity floor on the selected
candidate. These are initial fixed settings. No audit sweeps were run.

The [Jev adapter](m2/decision.py) follows the [TypeSafe quickstart](https://docs.typesafe.ai/introduction/quickstart),
[synchronous client](https://docs.typesafe.ai/sdk/python/api/clients/sync) and
[Choice contract](https://docs.typesafe.ai/primitives/choice). It uses
`TypeSafeClient.system_one`, typed Choice criteria, timeout 10 seconds and
zero retries. It checks the returned model ID, choice, probability distribution,
confidence and token counts. Missing credentials, malformed replies and errors
fail closed. Noul is optional and omitted. The offline mock always selects rank
one and is labeled separately. SDK behavior was exercised through a test double.
The package index was unavailable here, so installation of typesafe-sdk 0.7.6,
access to jev-1.14.0 and live behavior remain unverified.

A future live smoke requires separate authorization, the optional
[SDK pin](requirements-jev.txt), a local TYPESAFE_API_KEY and both
`--live-jev-smoke` and `--allow-paid-api` on the default dev split. Its budget
is one synthetic request. The ordinary benchmark cannot make paid calls.
No live Jev conclusions, LLM-only comparison, LLM fallback, net savings or
break-even estimates are available. Missing costs are null.

### Policy and isolation

[Registry and validation](m2/retail.py) use a read-only subset of the
[τ-bench 2.0.0 retail policy](https://github.com/sierra-research/tau2-bench/blob/989d3285ae669e49503324bdb9981bf14fccedeb/data/tau2/domains/retail/policy.md)
and [tool signature](https://github.com/sierra-research/tau2-bench/blob/989d3285ae669e49503324bdb9981bf14fccedeb/src/tau2/domains/retail/tools.py).
The fixture supplies prior authentication and one user's scope. A local
projection of get_order_details checks ownership and exposes only order state.
The two eligibility procedures answer only whether status is delivered for
returns or pending for cancellations. No refunds, confirmations, item checks
or database updates are simulated. Unsupported states abstain.

A single-use request ID prevents replay within a run. The simulator checks
policy, ownership, scope, state, complete intent and the original argument
binding again before execution. Its [pinned worker](m2/worker.py) receives only
an allowlisted key and status enum, with an empty environment, isolated Python,
an audit hook, a one-second timeout and CPU limit. Linux enforces a 128 MiB
address-space limit. macOS rejected that resource limit, so it checks peak RSS
before returning a result. The Mac check cannot prevent allocation. This
boundary assumes trusted reviewed code and immutable deployment files.
It is unsuitable for arbitrary generated code. No generated code is accepted.

### Evaluation integrity

The [manifest](m2/data/manifest.json) pins the training phrases, weights,
dev and audit request and label files. Each split contains 12 eligible and
12 ineligible synthetic requests. Wording groups differ across splits, with
shared procedure families, order fixtures and policy. The same author wrote
the examples and labels. Treat both sets as provisional until independently
adjudicated. For a new reviewed version, have two reviewers independently
label eligibility, procedure, arguments, ambiguity, policy and expected result
from the visible session. Record agreement, adjudicate conflicts and freeze
new hashes before evaluation. Keep this version unchanged.

[Evaluation](m2/evaluation.py) passes only the request ID, text and observed
context into the router. The scorer joins gold afterward and requires correct
arguments and output for successful reuse. Logs omit the request text, raw
order IDs, credentials and exception bodies. The hashes are for synthetic
fixtures only. Each run records source hashes because the supplied directory
has no Git metadata. Registry output contracts and retirement instructions
are separate from the closed handoff metadata schema.

Official tasks, the complete simulator, independent review, trajectory-based
procedure construction, and the official evaluator remain future work.
