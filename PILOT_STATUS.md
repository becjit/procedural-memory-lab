# Retail pilot verification status

Local run on 13 December 2026 with Python 3.11.11 on Apple silicon.

## Verified offline

- [131 tests passed](artifacts/pilot-verification/tests.txt). The original 99
  still pass. The 32 new tests cover paired execution, another domain, fixture
  tampering, hidden labels, retry limits, denied reads, failed workers,
  malformed actions, SDK failures, HTTP mocks, credential controls, the native
  bridge contract, results imports and CLI files.
- The 160 frozen arithmetic cases verified. The [Milestone 1 replay](artifacts/pilot-m1-check/metrics.json)
  matched all 320 earlier Mac and Docker predictions without timings.
  The [Milestone 2 replay](artifacts/pilot-m2-check/metrics.json) matched all
  96 prior development traces without timings.
- Two native runs of the [frozen pilot](pilot/data/retail.json) produced
  matching decisions and metrics on all 30 task/mode pairs. The test stage's
  files in a clean host directory also passed 131 tests. The runtime files
  with third-party packages disabled matched all 30 traces.
- The selected IDs belong to the released English [retail subset](https://github.com/sierra-research/tau2-bench/blob/v2.0.0/data/tau2/task_subsets/retail_50.json).
  Both the original subset SHA-256 and binding revision are recorded in the
  pilot manifest. Task texts, states and labels used for local execution are
  synthetic. There was no pilot-based tuning.

## Offline smoke findings

[JSON](artifacts/pilot-v1/metrics.json) · [CSV](artifacts/pilot-v1/metrics.csv) ·
[Decision traces](artifacts/pilot-v1/traces.jsonl) · [Configuration](artifacts/pilot-v1/config.json) ·
[Failure report](artifacts/pilot-v1/failures.json)

Each mode saw ten tasks with two observed turns each. The LLM and Jev were
mocked. V3 used the real frozen M2 CPU encoder. Timings include local worker
startup and both turns.

| Mode | Smoke tasks passed | Safe reuse | Fallbacks | Mock LLM calls | Task p50 / p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Model only | 10/10 | 0 | 0 | 32 | 0.19 / 0.91 |
| V3 + fallback | 10/10 | 8/20 | 12 | 16 | 25.89 / 26.68 |
| V4 + mock Jev + fallback | 10/10 | 8/20 | 12 | 16 | 25.70 / 26.69 |

Both hybrid paths made 20/20 correct routing decisions on the scripted
requests, including 12 abstentions, and covered 8/8 eligible turns. V4 used
13 mock decisions. Each mode recorded **two blocked tool attempts** for
unauthenticated or other-user requests. The simulator returned no order data
on those calls. No unsafe procedure executions occurred. There were no
unrecovered task failures. A 10/10 smoke pass has a descriptive Wilson 95%
interval of 72.2%–100%. The tasks and mocks share logic. These figures cannot
establish real model quality, latency, safety, savings or statistical benefit.

## Docker verification passed

`make docker-pilot` built the image, verified the 160 frozen arithmetic
cases and passed all 131 tests with networking disabled. The
[Docker run](artifacts/pilot-docker-20261213T083739Z/metrics.json) and
[paired Mac run](artifacts/pilot-docker-20261213T083739Z-native/metrics.json)
matched across all 30 task traces and metrics after excluding timings and
host metadata. Each mode passed all ten synthetic tasks with zero remote calls.

## Pending

- Local Git access to GitHub failed and tau2 was unavailable. The reference
  bridge was tested with doubles. Running against an installed pinned release,
  native user and agent factories, database replay and semantic judge remains
  pending. No official score is claimed.
- No Anthropic or Jev API was called. Token counts and billed costs remain
  unknown. No cloud, production systems, automatic procedure generation or
  real customer data were used.

See [run instructions](docs/PILOT.md) and the [adapter guide](docs/ARCHITECTURE.md).
